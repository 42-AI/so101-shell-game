from typing import Optional
import cv2

import numpy as np
from ultralytics import YOLO

from vision.calibration import HomographyCalibrator
from vision.scene import Scene, SceneObject
from config_argparse import args


class Detector:
    def __init__(
        self,
        model_path: str = "yolo26n.pt",
        conf_threshold: float = 0.5,
        calibrator: Optional[HomographyCalibrator] = None,
        labels: Optional[set[str]] = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence_threshold = conf_threshold
        self.calibrator = calibrator
        # Keep only these YOLO classes (None keeps everything).
        self.labels = labels

    def is_black_screen(self, frame: np.ndarray):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return np.mean(gray) < 20

    def detect(self, frame: np.ndarray) -> Scene:
        if args.cpu:
            results = self.model(frame, verbose=False, device="cpu")
            print("cpu")
        else:
            results = self.model(frame, verbose=False)
            print("gpu")
        objects: list[SceneObject] = []
        object_index = 1
        for result in results:
            for box in result.boxes:
                confidence = float(box.conf[0])
                if confidence < self.confidence_threshold:
                    continue
                class_id = int(box.cls[0])
                label = self.model.names[class_id]
                if self.labels is not None and label not in self.labels:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                bbox = [
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                ]
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                position = None
                if self.calibrator is not None:
                    position = self.calibrator.pixel_to_world(
                        center_x, center_y
                    )
                objects.append(
                    SceneObject(
                        id=f"object_{object_index}",
                        label=label,
                        bbox=bbox,
                        center_pixel=[center_x, center_y],
                        confidence=round(confidence, 3),
                        position=position,
                    )
                )
                object_index += 1

        return Scene(objects=objects)
