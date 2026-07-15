import cv2
import numpy as np

class OpenCVCamera:
    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {camera_index}")

    def read(self) -> np.ndarray:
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

    def release(self) -> None:
        pass
