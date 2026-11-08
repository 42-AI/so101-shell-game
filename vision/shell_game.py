"""Shell game logic: which cup hides the ball, and was it found?

Both checks take frames one by one, so the same code runs on a recorded
video (simulation: watch_shuffle / analyze_result_video) and, later, on the
live camera stream.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, Optional

import cv2
import numpy as np

from vision.vision_service import (
    BALL_LABEL,
    CUP_LABEL,
    MotionDetector,
    ObjectTracker,
    Track,
)

CUP_TASKS = ("left_cup", "middle_cup", "right_cup")
CUP_NAMES = {
    "left_cup": "de gauche",
    "middle_cup": "du milieu",
    "right_cup": "de droite",
}
# Simulated camera rate when processing a recorded video.
SIM_FPS = 20.0
# The ball must be seen this many frames in a row to count as found
# (0.15 s at 20 fps): a single-frame false positive is not a win.
MIN_BALL_FRAMES = 3
# The shuffle is over once the cups stay still this long, counted only
# after the ball has been covered (cups are also still before the game).
SHUFFLE_DONE_AFTER_S = 3.0
# Two cups whose centres come this close "cross": their ids may swap, so
# the other cup becomes a plausible alternative.
CROSS_PIXELS = 70.0
# A cup that moves this far from where it started was lifted.
LIFT_PIXELS = 30.0

Outcome = Literal["ball_found", "lifted_no_ball", "not_lifted"]
OUTCOME_SENTENCES = {
    "ball_found": "🎯 La balle est là !",
    "lifted_no_ball": "👀 Pas de balle sous ce verre...",
    "not_lifted": "⚠️ Le verre n'a pas bougé : le bras a raté son coup.",
}


class BallFollower:
    """Follows the cup that covers the ball.

    While the ball is visible we remember where it is. When it disappears,
    the cup whose rim (bottom-centre of its box) is nearest to the ball's
    last position is the one that covered it; from then on we follow that
    cup's track id. If the ball shows up again, we start over.

    It also notes which other cups came close to the followed one: there
    the ids may have swapped, so the closest one is the fallback guess.
    """

    def __init__(self) -> None:
        self.ball_last: Optional[tuple[int, int]] = None
        self.target_id: Optional[int] = None
        self.covered_at: Optional[float] = None
        # cup id -> (last centre, frame index when last seen)
        self.cups_last: dict[int, tuple[tuple[int, int], int]] = {}
        # other cup id -> closest distance to the followed cup
        self.closest: dict[int, float] = {}
        self.crossings = 0
        self._near: set[int] = set()
        self._frame = 0

    def update(self, tracks: list[Track], t: float = 0.0) -> None:
        cups = [c for c in tracks if c.label == CUP_LABEL]
        balls = [b for b in tracks if b.label == BALL_LABEL]
        for cup in cups:
            if cup.track_id is not None:
                self.cups_last[cup.track_id] = (cup.center, self._frame)

        if balls:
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
        """Rank the 3 most recently seen cups by x (camera point of view)."""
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
        """"left_cup" / "middle_cup" / "right_cup", or None if unknown."""
        return self._task_of(self.target_id)

    def alternative(self) -> Optional[str]:
        """The cup most likely swapped with the followed one, if any."""
        crossed = {i: d for i, d in self.closest.items() if d < CROSS_PIXELS}
        if not crossed:
            return None
        return self._task_of(min(crossed, key=crossed.get))


def iter_video(
    path: str, fps: float = SIM_FPS
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (video time, frame) as if a camera filmed at `fps`."""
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


@dataclass(frozen=True)
class ShuffleResult:
    # "left_cup" / "middle_cup" / "right_cup", or None if unknown.
    ball_cup: Optional[str]
    # Cup the vision hesitated with (ids may have swapped), or None.
    alternative: Optional[str]
    # Video time (s) when the shuffle was considered finished.
    finished_at: float
    # True: cups still for SHUFFLE_DONE_AFTER_S. False: the video ended first.
    stopped_moving: bool
    # Shuffle length (ball covered -> cups stopped), in seconds.
    duration: float
    # How many times another cup crossed the one hiding the ball.
    crossings: int


def watch_shuffle(path: str, tracker: ObjectTracker) -> ShuffleResult:
    """Watch the shuffle video until the cups stop moving.

    Follows the cup that covers the ball; the shuffle is finished once the
    ball is covered and the cups have not moved for SHUFFLE_DONE_AFTER_S.
    """
    tracker.reset()
    follower = BallFollower()
    motion = MotionDetector()
    t = 0.0
    stopped = False
    for t, frame in iter_video(path):
        tracks = tracker.process(frame, now=t)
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


def analyze_result_video(path: str, tracker: ObjectTracker) -> Outcome:
    """What happened when the robot tried to lift a cup.

    "ball_found"      the ball is clearly seen (MIN_BALL_FRAMES in a row)
    "lifted_no_ball"  a cup moved LIFT_PIXELS or more, but no ball
    "not_lifted"      no cup moved: the arm missed
    """
    tracker.reset()
    start: dict[int, tuple[int, int]] = {}
    lifted = False
    streak = 0
    for t, frame in iter_video(path):
        tracks = tracker.process(frame, now=t)
        if any(tr.label == BALL_LABEL for tr in tracks):
            streak += 1
            if streak >= MIN_BALL_FRAMES:
                return "ball_found"
        else:
            streak = 0
        for cup in tracks:
            if cup.label != CUP_LABEL or cup.track_id is None:
                continue
            x0, y0 = start.setdefault(cup.track_id, cup.center)
            if np.hypot(cup.center[0] - x0, cup.center[1] - y0) >= LIFT_PIXELS:
                lifted = True
    return "lifted_no_ball" if lifted else "not_lifted"


def ball_position_sentence(
    task: Optional[str], alternative: Optional[str] = None
) -> str:
    if task is None:
        return "Je n'ai pas réussi à voir sous quel verre est la balle."
    sentence = f"La balle se trouve sous le verre {CUP_NAMES[task]}."
    if alternative and alternative != task:
        sentence += (
            f" (J'hésite avec celui {CUP_NAMES[alternative]} :"
            " ils se sont croisés.)"
        )
    return sentence
