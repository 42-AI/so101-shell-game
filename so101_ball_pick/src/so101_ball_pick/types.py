"""Types de données partagés. Unités internes: mètres, radians, secondes."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class VerificationStatus(str, Enum):
    """Résultat d'une vérification visuelle."""

    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    UNCERTAIN = "UNCERTAIN"


class FailureReason(str, Enum):
    """Causes d'échec journalisées de façon stable (grep-able)."""

    NONE = "NONE"
    NO_BALL_DETECTED = "NO_BALL_DETECTED"
    DETECTION_UNSTABLE = "DETECTION_UNSTABLE"
    TARGET_OUT_OF_WORKSPACE = "TARGET_OUT_OF_WORKSPACE"
    CALIBRATION_MISSING = "CALIBRATION_MISSING"
    CALIBRATION_INACCURATE = "CALIBRATION_INACCURATE"
    MOTION_FAILED = "MOTION_FAILED"
    GRASP_NOT_VERIFIED = "GRASP_NOT_VERIFIED"
    PLACE_NOT_VERIFIED = "PLACE_NOT_VERIFIED"
    CAMERA_FAILURE = "CAMERA_FAILURE"
    ABORTED = "ABORTED"


@dataclass
class BallDetection:
    """Détection d'une balle dans le plan image."""

    found: bool
    u_px: float = float("nan")
    v_px: float = float("nan")
    radius_px: float = float("nan")
    area_px: float = float("nan")
    circularity: float = float("nan")
    timestamp: float = 0.0
    debug_mask: Optional[np.ndarray] = field(default=None, repr=False)
    reason: str = ""

    def as_dict(self) -> dict:
        """Version sérialisable (sans le masque)."""
        return {
            "found": self.found,
            "u_px": self.u_px,
            "v_px": self.v_px,
            "radius_px": self.radius_px,
            "area_px": self.area_px,
            "circularity": self.circularity,
            "timestamp": self.timestamp,
            "reason": self.reason,
        }


@dataclass
class StableDetection:
    """Détection agrégée sur N frames."""

    ok: bool
    u_px: float = float("nan")
    v_px: float = float("nan")
    radius_px: float = float("nan")
    std_u_px: float = float("nan")
    std_v_px: float = float("nan")
    n_samples: int = 0
    reason: str = ""


@dataclass(frozen=True)
class TablePoint:
    """Point sur le plan de la table, exprimé dans le frame de base du robot."""

    x_m: float
    y_m: float


@dataclass(frozen=True)
class Pose6D:
    """Pose cartésienne complète, mètres et radians, dans le frame de base."""

    x_m: float
    y_m: float
    z_m: float
    roll_rad: float
    pitch_rad: float
    yaw_rad: float

    def with_z(self, z_m: float) -> "Pose6D":
        return Pose6D(self.x_m, self.y_m, z_m, self.roll_rad, self.pitch_rad, self.yaw_rad)

    def __str__(self) -> str:  # pragma: no cover - affichage
        return (
            f"(x={self.x_m:+.4f} m, y={self.y_m:+.4f} m, z={self.z_m:+.4f} m, "
            f"rpy=[{self.roll_rad:+.3f}, {self.pitch_rad:+.3f}, {self.yaw_rad:+.3f}] rad)"
        )


@dataclass
class CalibrationReport:
    """Métriques d'erreur d'une homographie, en mètres."""

    n_points: int
    n_inliers: int
    mean_err_m: float
    median_err_m: float
    rms_err_m: float
    max_err_m: float
    per_point_err_m: list
    inlier_mask: list

    def as_dict(self) -> dict:
        return {
            "n_points": int(self.n_points),
            "n_inliers": int(self.n_inliers),
            "mean_err_m": float(self.mean_err_m),
            "mean_err_mm": float(self.mean_err_m * 1000.0),
            "median_err_m": float(self.median_err_m),
            "median_err_mm": float(self.median_err_m * 1000.0),
            "rms_err_m": float(self.rms_err_m),
            "rms_err_mm": float(self.rms_err_m * 1000.0),
            "max_err_m": float(self.max_err_m),
            "max_err_mm": float(self.max_err_m * 1000.0),
            "per_point_err_mm": [float(e * 1000.0) for e in self.per_point_err_m],
            "inlier_mask": [int(i) for i in self.inlier_mask],
        }


@dataclass
class CycleResult:
    """Résultat d'un cycle pick-and-place complet."""

    success: bool
    reason: FailureReason = FailureReason.NONE
    grasp_check: VerificationStatus = VerificationStatus.UNCERTAIN
    place_check: VerificationStatus = VerificationStatus.UNCERTAIN
    ball_xy: Optional[TablePoint] = None
    message: str = ""
