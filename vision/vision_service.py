"""Background vision: one thread owns the agent camera and the YOLO model.

The thread reads frames, runs YOLO detection, gives each detection a stable
id and publishes the latest result as an immutable VisionSnapshot. The UI
and the agent only read snapshots, so neither ever blocks on the camera or
on inference.

Ids come from our own nearest-neighbour matching (_IdAssigner), not from
ByteTrack: ByteTrack drops boxes of fast-moving cups (new tracks wait to be
confirmed), which loses about a third of the cups during a shuffle.

Configuration (environment variables, all optional):
    CAMERA_IMAGE_PATH   static image instead of a camera (offline tests)
    AGENT_VIDEO_FILE    video file replayed in real time (offline tests)
    AGENT_CAMERA        agent camera: index ("2") or device ("/dev/video21")
    DETECTOR_MODEL      YOLO weights, default best.pt
    DETECTOR_IMGSZ      inference size, default 640
"""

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
CLASS_THRESHOLDS = {BALL_LABEL: 0.40, CUP_LABEL: 0.70}
# The game always has 3 cups and 1 ball: a reappearing object takes back a
# free existing id instead of getting a new one.
MAX_OBJECTS = {BALL_LABEL: 1, CUP_LABEL: 3}
# Same as the validation notebook: detect at a very low confidence, then
# apply the per-class thresholds above.
DETECT_CONF = 0.01
# A detection farther than this from every known object gets a new id.
MAX_JUMP_PIXELS = 200.0
# An object unseen for this long is forgotten (hand over a cup, ...).
FORGET_AFTER_S = 3.0
# Cups are "still" while every cup centre stays within this many pixels.
STILL_PIXELS = 15.0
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
    # Seconds since the cups last moved (0 while they move).
    still_for: float = 0.0
    error: Optional[str] = None

    def by_label(self, label: str) -> list[Track]:
        return [t for t in self.tracks if t.label == label]


@dataclass
class MotionDetector:
    reference: dict[int, tuple[int, int]] = field(default_factory=dict)
    still_since: float = field(default_factory=time.monotonic)

    def update(self, cups: list[Track], now: float) -> float:
        """Return how long the cups have been still, in seconds.

        Cups are matched by track id; a new or lost cup counts as movement.
        """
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
    """Stable ids for one class by nearest-neighbour matching.

    Each frame, detections are matched to the last known positions of
    recently seen objects (Hungarian algorithm on pixel distance). Objects
    hidden for a moment (hand over a cup) keep their id when they reappear
    near where they were last seen. With `max_objects` ids, a detection too
    far from everything takes the nearest free id rather than a new one.
    """

    def __init__(self, max_objects: Optional[int] = None) -> None:
        self.max_objects = max_objects
        self._next_id = 1
        # id -> (last center, last time seen)
        self._known: dict[int, tuple[tuple[int, int], float]] = {}

    def assign(
        self, centers: list[tuple[int, int]], now: float
    ) -> list[Optional[int]]:
        """Return one id per center; None marks a surplus detection."""
        self._known = {
            i: (c, t)
            for i, (c, t) in self._known.items()
            if now - t <= FORGET_AFTER_S
        }
        ids: list[Optional[int]] = [None] * len(centers)
        known_ids = list(self._known)
        if centers and known_ids:
            cost = np.array(
                [
                    [
                        np.hypot(cx - kx, cy - ky)
                        for (kx, ky), _ in (self._known[k] for k in known_ids)
                    ]
                    for cx, cy in centers
                ]
            )
            full = (
                self.max_objects is not None
                and len(known_ids) >= self.max_objects
            )
            for row, col in zip(*linear_sum_assignment(cost)):
                if full or cost[row, col] <= MAX_JUMP_PIXELS:
                    ids[row] = known_ids[col]
        for row, center in enumerate(centers):
            if ids[row] is None:
                if (
                    self.max_objects is not None
                    and len(self._known) >= self.max_objects
                ):
                    continue  # duplicate box: all objects already have ids
                ids[row] = self._next_id
                self._next_id += 1
            self._known[ids[row]] = (center, now)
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

    # ---- public API (thread-safe) -------------------------------------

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

    # ---- worker thread --------------------------------------------------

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
            except Exception as e:  # camera unplugged, busy device, ...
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

            # A static image would otherwise spin a CPU core at 100 %.
            spare = 1 / MAX_FPS - (time.monotonic() - now)
            if spare > 0:
                time.sleep(spare)

    def _reset_tracks(self) -> None:
        self.tracker.reset()
        self._motion = MotionDetector()

    def _track(self, frame: np.ndarray) -> list[Track]:
        return self.tracker.process(frame, time.monotonic())


class ObjectTracker:
    """YOLO detection + per-class stable ids, for live or offline frames.

    `now` is the frame time in seconds: the wall clock when live, the
    video time when processing a recorded video.
    """

    def __init__(
        self,
        model_path: str = "best.pt",
        imgsz: int = 640,
        device: Optional[str] = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.device = device
        self._assigners: dict[str, _IdAssigner] = {}

    def reset(self) -> None:
        self._assigners = {}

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

    def process(self, frame: np.ndarray, now: float) -> list[Track]:
        by_label = self.detect(frame)
        tracks: list[Track] = []
        for label, detections in by_label.items():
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


def make_tracker(cpu: bool = False) -> ObjectTracker:
    return ObjectTracker(
        model_path=os.environ.get("DETECTOR_MODEL", "best.pt"),
        imgsz=int(os.environ.get("DETECTOR_IMGSZ", "640")),
        device="cpu" if cpu else None,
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
    default_camera: int | str = 1, cpu: bool = False
) -> VisionService:
    """Process-wide singleton, started on first use.

    Modules are imported once per process, so Streamlit reruns and the
    agent graph all share this one camera and model.
    """
    global _service
    with _service_lock:
        if _service is None:
            _service = VisionService(
                camera=make_camera(default_camera),
                tracker=make_tracker(cpu),
            )
            _service.start()
        return _service
