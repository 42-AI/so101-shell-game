import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np

from vision.vision_service import (
    BALL_LABEL,
    CUP_LABEL,
    MotionDetector,
    ObjectTracker,
    Track,
    VisionService,
)

TrackStream = Iterable[tuple[float, list[Track]]]

CUP_TASKS = ("left_cup", "middle_cup", "right_cup")
CUP_NAMES = {
    "left_cup": "left",
    "middle_cup": "middle",
    "right_cup": "right",
}
SIM_FPS = 20.0
MIN_BALL_FRAMES = 3
SHUFFLE_DONE_AFTER_S = 3.0
CROSS_PIXELS = 70.0
LIFT_PIXELS = 30.0
PUT_DOWN_RATIO = 0.6

Outcome = Literal["ball_found", "lifted_no_ball", "not_lifted"]
OUTCOME_SENTENCES = {
    "ball_found": "The ball is here!",
    "lifted_no_ball": "No ball under this cup...",
    "not_lifted": "The cup did not move: the arm missed.",
}


class BallFollower:
    def __init__(self) -> None:
        self.ball_last: Optional[tuple[int, int]] = None
        self.target_id: Optional[int] = None
        self.covered_at: Optional[float] = None
        self.cups_last: dict[int, tuple[tuple[int, int], int]] = {}
        self.closest: dict[int, float] = {}
        self.crossings = 0
        self._near: set[int] = set()
        self._frame = 0
        self._ball_streak = 0

    def update(self, tracks: list[Track], t: float = 0.0) -> None:
        cups = [c for c in tracks if c.label == CUP_LABEL]
        balls = [b for b in tracks if b.label == BALL_LABEL]
        for cup in cups:
            if cup.track_id is not None:
                self.cups_last[cup.track_id] = (cup.center, self._frame)

        self._ball_streak = self._ball_streak + 1 if balls else 0
        ball_back = self.target_id is None or (
            self._ball_streak >= MIN_BALL_FRAMES
        )
        if balls and ball_back:
            self.ball_last = max(balls, key=lambda b: b.confidence).center
            self._start_over()
        elif self.ball_last is not None and self.target_id is None and cups:
            bx, by = self.ball_last
            covering = min(
                cups,
                key=lambda c: np.hypot(
                    (c.bbox[0] + c.bbox[2]) / 2 - bx, c.bbox[3] - by
                ),
            )
            self.target_id = covering.track_id
            self.covered_at = t
        elif self.target_id is not None:
            self._watch_crossings(cups)
        self._frame += 1

    def _start_over(self) -> None:
        self.target_id = None
        self.covered_at = None
        self.closest = {}
        self.crossings = 0
        self._near = set()

    def _watch_crossings(self, cups: list[Track]) -> None:
        target = next((c for c in cups if c.track_id == self.target_id), None)
        if target is None:
            return
        for other in cups:
            if other.track_id in (None, self.target_id):
                continue
            d = float(
                np.hypot(
                    other.center[0] - target.center[0],
                    other.center[1] - target.center[1],
                )
            )
            best = self.closest.get(other.track_id, d)
            self.closest[other.track_id] = min(best, d)
            if d < CROSS_PIXELS:
                if other.track_id not in self._near:
                    self.crossings += 1
                    self._near.add(other.track_id)
            else:
                self._near.discard(other.track_id)

    def _task_of(self, cup_id: Optional[int]) -> Optional[str]:
        if cup_id is None:
            return None
        recent = sorted(
            self.cups_last.items(), key=lambda kv: kv[1][1], reverse=True
        )[:3]
        if len(recent) < 3 or cup_id not in dict(recent):
            return None
        by_x = sorted(recent, key=lambda kv: kv[1][0][0])
        return CUP_TASKS[[i for i, _ in by_x].index(cup_id)]

    def answer(self) -> Optional[str]:
        return self._task_of(self.target_id)

    def alternative(self) -> Optional[str]:
        crossed = {i: d for i, d in self.closest.items() if d < CROSS_PIXELS}
        if not crossed:
            return None
        return self._task_of(min(crossed, key=crossed.get))


def iter_video(
    path: str, fps: float = SIM_FPS
) -> Iterator[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        k = 0
        while (index := round(k * video_fps / fps)) < n_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                break
            yield k / fps, frame
            k += 1
    finally:
        cap.release()


def video_tracks(path: str, tracker: ObjectTracker) -> Iterator[
    tuple[float, list[Track]]
]:
    tracker.reset()
    for t, frame in iter_video(path):
        yield t, tracker.process(frame, now=t)


def live_tracks(
    service: VisionService, timeout_s: float
) -> Iterator[tuple[float, list[Track]]]:
    service.reset_tracker()
    skip_until = service.snapshot().frame_id + 1
    last_id = skip_until
    start = time.monotonic()
    while (now := time.monotonic() - start) < timeout_s:
        snap = service.snapshot()
        if snap.error:
            raise RuntimeError(f"live vision: {snap.error}")
        if snap.frame_id <= last_id:
            time.sleep(0.01)
            continue
        last_id = snap.frame_id
        yield now, list(snap.tracks)


def recorded_tracks(path: str | Path) -> Iterator[tuple[float, list[Track]]]:
    t0 = None
    with open(path) as f:
        for line in f:
            frame = json.loads(line)
            t0 = frame["t"] if t0 is None else t0
            tracks = [
                Track(
                    track_id=d["track_id"],
                    label=d["label"],
                    confidence=d["confidence"],
                    bbox=tuple(d["bbox"]),
                    center=tuple(d["center"]),
                )
                for d in frame["tracks"]
            ]
            yield frame["t"] - t0, tracks


@dataclass(frozen=True)
class ShuffleResult:
    ball_cup: Optional[str]
    alternative: Optional[str]
    finished_at: float
    stopped_moving: bool
    duration: float
    crossings: int


def watch_shuffle(path: str, tracker: ObjectTracker) -> ShuffleResult:
    return follow_shuffle(video_tracks(path, tracker))


def analyze_result_video(path: str, tracker: ObjectTracker) -> Outcome:
    return judge_lift(video_tracks(path, tracker))


def follow_shuffle(stream: TrackStream) -> ShuffleResult:
    follower = BallFollower()
    motion = MotionDetector()
    t = 0.0
    stopped = False
    for t, tracks in stream:
        follower.update(tracks, t)
        still_for = motion.update(
            [c for c in tracks if c.label == CUP_LABEL], now=t
        )
        if (
            follower.target_id is not None
            and still_for >= SHUFFLE_DONE_AFTER_S
        ):
            stopped = True
            break
    duration = 0.0
    if follower.covered_at is not None:
        end = t - SHUFFLE_DONE_AFTER_S if stopped else t
        duration = max(0.0, end - follower.covered_at)
    return ShuffleResult(
        ball_cup=follower.answer(),
        alternative=follower.alternative(),
        finished_at=t,
        stopped_moving=stopped,
        duration=duration,
        crossings=follower.crossings,
    )


def judge_lift(stream: TrackStream) -> Outcome:
    start_bottom: dict[int, int] = {}
    highest: dict[int, int] = {}
    lowest_after: dict[int, int] = {}
    lifted = False
    streak = 0
    for _, tracks in stream:
        if any(tr.label == BALL_LABEL for tr in tracks):
            streak += 1
            if streak >= MIN_BALL_FRAMES:
                return "ball_found"
        else:
            streak = 0
        for cup in tracks:
            if cup.label != CUP_LABEL or cup.track_id is None:
                continue
            i, bottom = cup.track_id, cup.bbox[3]
            start = start_bottom.setdefault(i, bottom)
            if bottom < highest.get(i, bottom + 1):
                highest[i] = bottom
                lowest_after[i] = bottom
            lowest_after[i] = max(lowest_after[i], bottom)
            rise = start - highest[i]
            descent = lowest_after[i] - highest[i]
            if rise >= LIFT_PIXELS and descent >= PUT_DOWN_RATIO * rise:
                lifted = True
    return "lifted_no_ball" if lifted else "not_lifted"


def ball_position_sentence(
    task: Optional[str], alternative: Optional[str] = None
) -> str:
    if task is None:
        return "I could not see which cup hides the ball."
    sentence = f"The ball is under the {CUP_NAMES[task]} cup."
    if alternative and alternative != task:
        sentence += (
            f" (Or maybe the {CUP_NAMES[alternative]} one:"
            " they crossed.)"
        )
    return sentence
