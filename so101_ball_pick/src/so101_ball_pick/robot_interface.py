"""Contrat robot. La vision ne connaît QUE cette interface.

Remplacer MoveIt par un driver LeRobot direct, un service ROS 2 maison ou un
simulateur ne doit demander qu'une nouvelle implémentation de cette classe.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from .types import Pose6D


class RobotError(RuntimeError):
    """Échec de connexion, de planification ou d'exécution."""


class MotionResult:
    """Résultat d'un mouvement, avec un motif exploitable en cas d'échec."""

    def __init__(self, ok: bool, code: str = "OK", detail: str = "") -> None:
        self.ok = ok
        self.code = code
        self.detail = detail

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        return f"MotionResult(ok={self.ok}, code={self.code!r}, detail={self.detail!r})"


class RobotInterface(ABC):
    """Interface minimale de commande cartésienne.

    Conventions non négociables:
      - toutes les positions sont en MÈTRES, dans le frame de base configuré;
      - toutes les orientations sont en RADIANS (roll, pitch, yaw);
      - `speed_scale` est un facteur dans ]0, 1] appliqué aux limites max.
    """

    @abstractmethod
    def connect(self) -> None:
        """Établit la connexion. Lève RobotError si impossible."""

    @abstractmethod
    def disconnect(self) -> None:
        """Libère proprement les ressources."""

    @abstractmethod
    def move_to_pose(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        roll_rad: float,
        pitch_rad: float,
        yaw_rad: float,
        speed_scale: float = 0.2,
    ) -> MotionResult:
        """Mouvement planifié vers une pose cartésienne absolue."""

    @abstractmethod
    def move_cartesian_vertical(self, target_z_m: float, speed_scale: float = 0.1) -> MotionResult:
        """Translation purement verticale en gardant X, Y et l'orientation."""

    @abstractmethod
    def open_gripper(self) -> MotionResult: ...

    @abstractmethod
    def close_gripper(self) -> MotionResult: ...

    @abstractmethod
    def get_current_pose(self) -> Optional[Pose6D]:
        """Pose courante de l'effecteur, ou None si indisponible."""

    @abstractmethod
    def go_home(self, speed_scale: float = 0.2) -> MotionResult:
        """Retour à la pose home configurée."""

    @abstractmethod
    def stop(self) -> None:
        """Arrêt immédiat de tout mouvement en cours."""

    # ------------------------------------------------------------- confort

    def move_to(self, pose: Pose6D, speed_scale: float = 0.2) -> MotionResult:
        """Surcharge pratique acceptant un Pose6D."""
        return self.move_to_pose(
            pose.x_m, pose.y_m, pose.z_m,
            pose.roll_rad, pose.pitch_rad, pose.yaw_rad,
            speed_scale,
        )

    def __enter__(self) -> "RobotInterface":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.stop()
        finally:
            self.disconnect()
