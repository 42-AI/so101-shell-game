import cv2
import numpy as np
import sys
import time


class OpenCVCamera:
    def __init__(self, camera_index: int | str = 0) -> None:
        self.camera_index = camera_index
        self.cap = None
        self.open()

    def open(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            return
        if sys.platform.startswith("linux"):
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        else:
            self.cap = cv2.VideoCapture(self.camera_index)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # Keep only the latest frame: when inference is slower than the
        # camera, read() must not return stale buffered frames.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {self.camera_index}")

        time.sleep(0.5)
        for _ in range(5):
            self.cap.read()

    def read(self) -> np.ndarray:
        # Reopen if a previous reopen failed (e.g. camera still busy).
        self.open()
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read frame from camera")
        return frame

    def release(self) -> None:
        self.cap.release()


class StaticImageCamera:
    def __init__(self, image_path: str) -> None:
        self.frame = cv2.imread(image_path)
        if self.frame is None:
            raise RuntimeError(f"Cannot read image at {image_path}")

    def read(self) -> np.ndarray:
        return self.frame.copy()

    def open(self) -> None:
        pass

    def release(self) -> None:
        pass


class VideoFileCamera:
    """Replays a video file in real time, looping, like a live camera.

    Frames are skipped when the reader is slower than the video, so a
    recorded shuffle is tracked under the same conditions as a live one.
    """

    def __init__(self, video_path: str) -> None:
        self.video_path = video_path
        self.cap = None
        self.open()

    def open(self) -> None:
        if self.cap is not None and self.cap.isOpened():
            return
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video {self.video_path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._restart()

    def _restart(self) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._pos = 0
        self._t0 = time.monotonic()

    def read(self) -> np.ndarray:
        self.open()
        target = int((time.monotonic() - self._t0) * self.fps)
        if self.n_frames > 0 and target >= self.n_frames:
            self._restart()
            target = 0
        if self._pos > target:
            # Reader is ahead of real time: wait for the next frame.
            time.sleep((self._pos - target) / self.fps)
        while self._pos < target:
            self.cap.grab()
            self._pos += 1
        ret, frame = self.cap.read()
        self._pos += 1
        if not ret:
            self._restart()
            ret, frame = self.cap.read()
            self._pos += 1
            if not ret:
                raise RuntimeError(f"Failed to read {self.video_path}")
        return frame

    def release(self) -> None:
        self.cap.release()
