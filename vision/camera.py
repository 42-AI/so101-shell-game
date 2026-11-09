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
