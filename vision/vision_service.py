import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, TextIO

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from vision.camera import OpenCVCamera, StaticImageCamera, VideoFileCamera

BALL_LABEL = "ball-magnus"
CUP_LABEL = "cup"
CLASS_THRESHOLDS = {BALL_LABEL: 0.40, CUP_LABEL: 0.80}
MAX_OBJECTS = {BALL_LABEL: 1, CUP_LABEL: 3}
DETECT_CONF = 0.01
MAX_JUMP_PIXELS = 200.0
FORGET_AFTER_S = 3.0
MAX_COAST_S = 0.3
VELOCITY_SMOOTHING = 0.5
RECENT_S = 0.1
RECENT_JUMP_PIXELS = 80.0
STILL_PIXELS = 15.0
YOLO_TRACKERS = {
    "bytetrack": Path(__file__).with_name("bytetrack_cups.yaml"),
    "botsort": Path(__file__).with_name("botsort_cups.yaml"),
}
YOLO_TRACK_CONF = 0.1
MAX_FPS = 30.0

COLORS = {BALL_LABEL: (0, 140, 255), CUP_LABEL: (80, 200, 80)}


@dataclass(frozen=True)
class Track:
    track_id: Optional[int]
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]


@dataclass(frozen=True)
class VisionSnapshot:
    frame_id: int = -1
    timestamp: float = 0.0
    frame: Optional[np.ndarray] = None
    annotated: Optional[np.ndarray] = None
    tracks: tuple[Track, ...] = ()
    fps: float = 0.0
    still_for: float = 0.0
    error: Optional[str] = None

    def by_label(self, label: str) -> list[Track]:
        return [t for t in self.tracks if t.label == label]


@dataclass
class MotionDetector:
    reference: dict[int, tuple[int, int]] = field(default_factory=dict)
    still_since: float = field(default_factory=time.monotonic)

    def update(self, cups: list[Track], now: float) -> float:
        positions = {
            c.track_id: c.center for c in cups if c.track_id is not None
        }
        moved = positions.keys() != self.reference.keys() or any(
            np.hypot(x - self.reference[i][0], y - self.reference[i][1])
            > STILL_PIXELS
            for i, (x, y) in positions.items()
        )
        if moved:
            self.reference = positions
            self.still_since = now
        return now - self.still_since


class _IdAssigner:
    def __init__(self, max_objects: Optional[int] = None) -> None:
        self.max_objects = max_objects
        self._next_id = 1
        self._known: dict[int, tuple[tuple[int, int], float]] = {}
        self._velocity: dict[int, tuple[float, float]] = {}

    def _predicted(self, i: int, now: float) -> tuple[float, float]:
        (x, y), t = self._known[i]
        vx, vy = self._velocity.get(i, (0.0, 0.0))
        dt = min(now - t, MAX_COAST_S)
        return x + vx * dt, y + vy * dt

    def _remember(self, i: int, center: tuple[int, int], now: float) -> None:
        if i in self._known:
            (x, y), t = self._known[i]
            dt = now - t
            if dt > 0:
                vx, vy = self._velocity.get(i, (0.0, 0.0))
                a = VELOCITY_SMOOTHING
                self._velocity[i] = (
                    a * (center[0] - x) / dt + (1 - a) * vx,
                    a * (center[1] - y) / dt + (1 - a) * vy,
                )
        else:
            self._velocity[i] = (0.0, 0.0)
        self._known[i] = (center, now)

    def _match(
        self,
        centers: list[tuple[int, int]],
        ids: list[Optional[int]],
        track_ids: list[int],
        now: float,
        gate: Optional[float],
    ) -> None:
        rows = [r for r in range(len(centers)) if ids[r] is None]
        if not rows or not track_ids:
            return
        predicted = [self._predicted(k, now) for k in track_ids]
        cost = np.array(
            [
                [
                    np.hypot(centers[r][0] - px, centers[r][1] - py)
                    for px, py in predicted
                ]
                for r in rows
            ]
        )
        for r, c in zip(*linear_sum_assignment(cost)):
            if gate is None or cost[r, c] <= gate:
                ids[rows[r]] = track_ids[c]

    def assign(
        self, centers: list[tuple[int, int]], now: float
    ) -> list[Optional[int]]:
        """Return one id per center; None marks a surplus detection."""
        self._known = {
            i: (c, t)
            for i, (c, t) in self._known.items()
            if now - t <= FORGET_AFTER_S
        }
        self._velocity = {
            i: v for i, v in self._velocity.items() if i in self._known
        }
        ids: list[Optional[int]] = [None] * len(centers)
        known_ids = list(self._known)
        full = (
            self.max_objects is not None
            and len(known_ids) >= self.max_objects
        )
        recent = [k for k in known_ids if now - self._known[k][1] <= RECENT_S]
        self._match(centers, ids, recent, now, RECENT_JUMP_PIXELS)
        left = [k for k in known_ids if k not in ids]
        self._match(centers, ids, left, now, None if full else MAX_JUMP_PIXELS)
        for row, center in enumerate(centers):
            if ids[row] is None:
                if (
                    self.max_objects is not None
                    and len(self._known) >= self.max_objects
                ):
                    continue
                ids[row] = self._next_id
                self._next_id += 1
            self._remember(ids[row], center, now)
        return ids


class VisionService:
    def __init__(self, camera, tracker: "ObjectTracker") -> None:
        self.camera = camera
        self.tracker = tracker

        self._lock = threading.Lock()
        self._snapshot = VisionSnapshot()
        self._motion = MotionDetector()
        self._record_file: Optional[TextIO] = None
        self._record_path: Optional[Path] = None
        self._reset_requested = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="vision", daemon=True
        )

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.stop_recording()
        self.camera.release()

    def snapshot(self) -> VisionSnapshot:
        with self._lock:
            return self._snapshot

    def reset_tracker(self) -> None:
        """Forget all track ids (call at the start of each game)."""
        with self._lock:
            self._reset_requested = True

    def start_recording(self, path: str | Path) -> Path:
        """Append one JSON line per processed frame to `path`."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self._record_file is not None:
                self._record_file.close()
            self._record_file = path.open("w")
            self._record_path = path
        return path

    def stop_recording(self) -> Optional[Path]:
        with self._lock:
            path = self._record_path
            if self._record_file is not None:
                self._record_file.close()
            self._record_file = None
            self._record_path = None
        return path

    @property
    def recording(self) -> Optional[Path]:
        with self._lock:
            return self._record_path

    def _run(self) -> None:
        frame_id = 0
        fps = 0.0
        last = time.monotonic()
        while not self._stop.is_set():
            try:
                frame = self.camera.read()
                with self._lock:
                    reset, self._reset_requested = self._reset_requested, False
                if reset:
                    self._reset_tracks()
                tracks = self._track(frame)
            except Exception as e:
                with self._lock:
                    self._snapshot = VisionSnapshot(
                        frame_id=frame_id,
                        timestamp=time.time(),
                        error=f"{type(e).__name__}: {e}",
                    )
                time.sleep(1.0)
                continue

            now = time.monotonic()
            dt = now - last
            last = now
            if dt > 0:
                fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
            still_for = self._motion.update(
                [t for t in tracks if t.label == CUP_LABEL], now
            )
            snapshot = VisionSnapshot(
                frame_id=frame_id,
                timestamp=time.time(),
                frame=frame,
                annotated=_annotate(frame, tracks),
                tracks=tuple(tracks),
                fps=fps,
                still_for=still_for,
            )
            with self._lock:
                self._snapshot = snapshot
                if self._record_file is not None:
                    self._record_file.write(_to_json_line(snapshot) + "\n")
                    self._record_file.flush()
            frame_id += 1

            spare = 1 / MAX_FPS - (time.monotonic() - now)
            if spare > 0:
                time.sleep(spare)

    def _reset_tracks(self) -> None:
        self.tracker.reset()
        self._motion = MotionDetector()

    def _track(self, frame: np.ndarray) -> list[Track]:
        return self.tracker.process(frame, time.monotonic())


class ObjectTracker:
    def __init__(
        self,
        model_path: str = "best.pt",
        imgsz: int = 640,
        device: Optional[str] = None,
        tracker: str = "custom",
    ) -> None:
        if tracker != "custom" and tracker not in YOLO_TRACKERS:
            raise ValueError(
                f"TRACKER must be custom or one of {list(YOLO_TRACKERS)}"
            )
        self.model = YOLO(model_path, task="detect")
        self.imgsz = imgsz
        self.device = device
        self.tracker = tracker
        self._assigners: dict[str, _IdAssigner] = {}

    def reset(self) -> None:
        self._assigners = {}
        predictor = getattr(self.model, "predictor", None)
        for t in getattr(predictor, "trackers", None) or []:
            t.reset()

    def detect(
        self, frame: np.ndarray
    ) -> dict[str, list[tuple[float, tuple[int, ...]]]]:
        """Thresholded detections grouped by label: (conf, bbox) pairs."""
        result = self.model(
            frame,
            conf=DETECT_CONF,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        by_label: dict[str, list[tuple[float, tuple[int, ...]]]] = {}
        boxes = result.boxes
        for cls, conf, xyxy in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()
        ):
            label = self.model.names[int(cls)]
            threshold = CLASS_THRESHOLDS.get(label)
            if threshold is None or conf < threshold:
                continue
            bbox = tuple(int(v) for v in xyxy)
            by_label.setdefault(label, []).append((conf, bbox))
        return by_label

    def _process_yolo(self, frame: np.ndarray) -> list[Track]:
        result = self.model.track(
            frame,
            persist=True,
            tracker=str(YOLO_TRACKERS[self.tracker]),
            conf=YOLO_TRACK_CONF,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes.id is None:
            return []
        by_label: dict[str, list] = {}
        for cls, conf, xyxy, tid in zip(
            boxes.cls.tolist(),
            boxes.conf.tolist(),
            boxes.xyxy.tolist(),
            boxes.id.int().tolist(),
        ):
            label = self.model.names[int(cls)]
            threshold = CLASS_THRESHOLDS.get(label)
            if threshold is None or conf < threshold:
                continue
            bbox = tuple(int(v) for v in xyxy)
            by_label.setdefault(label, []).append((conf, bbox, tid))
        tracks: list[Track] = []
        for label, dets in by_label.items():
            limit = MAX_OBJECTS.get(label)
            for conf, (x1, y1, x2, y2), tid in sorted(
                dets, key=lambda d: d[0], reverse=True
            )[:limit]:
                tracks.append(
                    Track(
                        track_id=tid,
                        label=label,
                        confidence=round(conf, 3),
                        bbox=(x1, y1, x2, y2),
                        center=((x1 + x2) // 2, (y1 + y2) // 2),
                    )
                )
        return tracks

    def process(self, frame: np.ndarray, now: float) -> list[Track]:
        if self.tracker != "custom":
            return self._process_yolo(frame)
        by_label = self.detect(frame)
        tracks: list[Track] = []
        for label, detections in by_label.items():
            limit = MAX_OBJECTS.get(label)
            if limit is not None:
                detections = sorted(
                    detections, key=lambda d: d[0], reverse=True
                )[:limit]
            centers = [
                ((x1 + x2) // 2, (y1 + y2) // 2)
                for _, (x1, y1, x2, y2) in detections
            ]
            assigner = self._assigners.setdefault(
                label, _IdAssigner(MAX_OBJECTS.get(label))
            )
            ids = assigner.assign(centers, now)
            for track_id, center, (conf, bbox) in zip(
                ids, centers, detections
            ):
                if track_id is None:
                    continue
                tracks.append(
                    Track(
                        track_id=track_id,
                        label=label,
                        confidence=round(conf, 3),
                        bbox=bbox,
                        center=center,
                    )
                )
        return tracks


def _annotate(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
    out = frame.copy()
    for t in tracks:
        color = COLORS.get(t.label, (255, 255, 255))
        x1, y1, x2, y2 = t.bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.circle(out, t.center, 4, color, -1)
        tid = "?" if t.track_id is None else t.track_id
        text = f"#{tid} {t.label} {t.confidence:.2f}"
        cv2.putText(
            out, text, (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )
    return out


def _to_json_line(snapshot: VisionSnapshot) -> str:
    return json.dumps(
        {
            "frame_id": snapshot.frame_id,
            "t": round(snapshot.timestamp, 3),
            "still_for": round(snapshot.still_for, 2),
            "tracks": [asdict(t) for t in snapshot.tracks],
        }
    )


def make_tracker(
    cpu: bool = False,
    model_path: Optional[str] = None,
    device: Optional[str] = None,
) -> ObjectTracker:
    """`device` wins over `cpu`; None lets YOLO pick the GPU if any."""
    return ObjectTracker(
        model_path=model_path or os.environ.get("DETECTOR_MODEL", "best.pt"),
        imgsz=int(os.environ.get("DETECTOR_IMGSZ", "640")),
        device=device or ("cpu" if cpu else None),
        tracker=os.environ.get("TRACKER", "custom"),
    )


def make_camera(default_index: int | str):
    if path := os.environ.get("CAMERA_IMAGE_PATH"):
        return StaticImageCamera(path)
    if path := os.environ.get("AGENT_VIDEO_FILE"):
        return VideoFileCamera(path)
    source = os.environ.get("AGENT_CAMERA", str(default_index))
    return OpenCVCamera(int(source) if source.isdigit() else source)


_service: Optional[VisionService] = None
_service_lock = threading.Lock()


def get_vision_service(
    default_camera: int | str = 1,
    cpu: bool = False,
    model_path: Optional[str] = None,
    device: Optional[str] = None,
) -> VisionService:
    global _service
    with _service_lock:
        if _service is None:
            tracker = make_tracker(cpu, model_path=model_path, device=device)
            _service = VisionService(
                camera=make_camera(default_camera),
                tracker=tracker,
            )
            _service.start()
        return _service
