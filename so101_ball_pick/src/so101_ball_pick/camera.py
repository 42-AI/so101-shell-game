"""Accès caméra. V1: webcam USB UVC via cv2.VideoCapture.

L'interface `CameraSource` existe pour permettre en V2 une source ROS 2
(souscription à un topic sensor_msgs/Image) sans toucher au reste du code.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import cv2
import numpy as np

from .logger import get_logger

log = get_logger("camera")


class CameraError(RuntimeError):
    """Erreur d'ouverture ou de capture caméra."""


class CameraSource(ABC):
    """Source d'images abstraite."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> Tuple[np.ndarray, float]:
        """Retourne (frame BGR, timestamp secondes). Lève CameraError si échec."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class UsbCamera(CameraSource):
    """Webcam USB UVC lue par OpenCV.

    Args:
        device: index (0, 1, ...) ou chemin `/dev/videoN`.
        width, height: résolution demandée (non garantie par le driver).
        fps: cadence demandée.
        fourcc: codec demandé, ex. "MJPG" (souvent requis pour du 1080p fluide).
        warmup_frames: frames jetées à l'ouverture (auto-exposition/balance).
        max_read_retries: nombre de relectures avant de lever CameraError.
        flip_horizontal/flip_vertical: correction de montage caméra.
    """

    def __init__(
        self,
        device: object = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        fourcc: Optional[str] = "MJPG",
        warmup_frames: int = 10,
        max_read_retries: int = 5,
        autofocus: Optional[bool] = None,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
    ) -> None:
        self.device = device
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.fourcc = fourcc
        self.warmup_frames = int(warmup_frames)
        self.max_read_retries = int(max_read_retries)
        self.autofocus = autofocus
        self.flip_horizontal = bool(flip_horizontal)
        self.flip_vertical = bool(flip_vertical)
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------ #

    @classmethod
    def from_config(cls, cfg: dict) -> "UsbCamera":
        """Construit depuis la section `camera:` de vision.yaml."""
        return cls(
            device=cfg.get("device", 0),
            width=cfg.get("width", 1280),
            height=cfg.get("height", 720),
            fps=cfg.get("fps", 30),
            fourcc=cfg.get("fourcc", "MJPG"),
            warmup_frames=cfg.get("warmup_frames", 10),
            max_read_retries=cfg.get("max_read_retries", 5),
            autofocus=cfg.get("autofocus", None),
            flip_horizontal=cfg.get("flip_horizontal", False),
            flip_vertical=cfg.get("flip_vertical", False),
        )

    def open(self) -> None:
        if self._cap is not None:
            return

        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise CameraError(f"Impossible d'ouvrir la caméra {self.device!r}")

        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # Tampon minimal: on veut la frame la plus récente, pas une frame en retard.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.autofocus is not None:
            # L'autofocus change l'intrinsèque => invalide l'homographie. À figer.
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self.autofocus else 0)

        self._cap = cap

        actual = self.actual_resolution()
        if actual != (self.width, self.height):
            log.warning(
                "Résolution demandée %dx%d, obtenue %dx%d. "
                "L'homographie est valide UNIQUEMENT pour la résolution de calibration.",
                self.width,
                self.height,
                actual[0],
                actual[1],
            )
        log.info("Caméra %r ouverte: %dx%d @ %.0f fps", self.device, actual[0], actual[1],
                 cap.get(cv2.CAP_PROP_FPS))

        for _ in range(self.warmup_frames):
            cap.read()

    def actual_resolution(self) -> Tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def read(self) -> Tuple[np.ndarray, float]:
        if self._cap is None:
            raise CameraError("read() appelé avant open()")

        last_err = ""
        for attempt in range(self.max_read_retries):
            ok, frame = self._cap.read()
            ts = time.time()
            if ok and frame is not None and frame.size > 0:
                if self.flip_horizontal:
                    frame = cv2.flip(frame, 1)
                if self.flip_vertical:
                    frame = cv2.flip(frame, 0)
                return frame, ts
            last_err = f"tentative {attempt + 1}/{self.max_read_retries} échouée"
            log.warning("Capture échouée (%s)", last_err)
            time.sleep(0.02)

        raise CameraError(f"Capture impossible après {self.max_read_retries} tentatives: {last_err}")

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            log.info("Caméra fermée")


def save_debug_frame(frame: np.ndarray, directory: str, prefix: str = "frame") -> str:
    """Sauvegarde une frame horodatée et retourne le chemin."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%1000:03d}.png")
    if not cv2.imwrite(path, frame):
        raise CameraError(f"Écriture impossible: {path}")
    log.info("Frame de debug sauvegardée: %s", path)
    return path


class Ros2ImageCamera(CameraSource):
    """V2 — source d'images via un topic ROS 2 sensor_msgs/Image.

    Volontairement non implémentée en V1: elle impose une dépendance rclpy +
    cv_bridge et un nom de topic que je ne connais pas pour ton setup.
    Renseigne `camera.ros_topic` dans vision.yaml puis implémente ici.
    """

    def __init__(self, topic: str, timeout_s: float = 2.0) -> None:
        self.topic = topic
        self.timeout_s = timeout_s

    def open(self) -> None:
        raise NotImplementedError(
            "Ros2ImageCamera est un point d'extension V2. "
            "Utilise UsbCamera en V1 (camera.backend: usb)."
        )

    def read(self):  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover
        pass


def build_camera(cfg: dict) -> CameraSource:
    """Fabrique une source selon `camera.backend` ('usb' ou 'ros2')."""
    backend = str(cfg.get("backend", "usb")).lower()
    if backend == "usb":
        return UsbCamera.from_config(cfg)
    if backend == "ros2":
        return Ros2ImageCamera(topic=cfg["ros_topic"], timeout_s=cfg.get("ros_timeout_s", 2.0))
    raise ValueError(f"camera.backend inconnu: {backend!r} (attendu: usb | ros2)")
