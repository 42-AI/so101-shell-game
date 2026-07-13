import cv2
import numpy as np


class HomographyCalibrator:
    def __init__(
        self,
        image_points: list[list[float]],
        world_points: list[list[float]],
    ) -> None:
        if len(image_points) != 4 or len(world_points) != 4:
            raise ValueError(
                "image_points and world_points must contain 4 points"
            )
        image_array = np.array(image_points, dtype=np.float32)
        world_array = np.array(world_points, dtype=np.float32)
        self.matrix, _ = cv2.findHomography(image_array, world_array)
        if self.matrix is None:
            raise RuntimeError("Failed to compute homography matrix")

    def pixel_to_world(self, x: float, y: float) -> list[float]:
        point = np.array([[[x, y]]], dtype=np.float32)
        world = cv2.perspectiveTransform(point, self.matrix)
        world_x = float(world[0][0][0])
        world_y = float(world[0][0][1])

        return [world_x, world_y, 0.0]
