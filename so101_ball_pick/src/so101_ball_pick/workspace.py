"""Zone de travail et garde-fous de sécurité, dans le frame de base robot.

Tout point calculé par la vision passe obligatoirement par `check()` avant
qu'une commande ne parte vers le robot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .logger import get_logger
from .types import Pose6D, TablePoint

log = get_logger("workspace")


class WorkspaceViolation(RuntimeError):
    """Cible ou mouvement hors des limites autorisées."""


@dataclass(frozen=True)
class WorkspaceCheck:
    """Résultat d'une vérification d'atteignabilité."""

    ok: bool
    code: str = "OK"
    detail: str = ""


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Test point-dans-polygone par lancer de rayon (ray casting).

    Implémentation locale et non OpenCV: le polygone est en mètres flottants,
    alors que cv2.pointPolygonTest travaille naturellement en pixels.
    """
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


@dataclass
class Workspace:
    """Limites géométriques et cinématiques autorisées.

    Toutes les distances sont en mètres, les vitesses sont des facteurs
    d'échelle sans dimension dans [0, 1] appliqués aux limites du contrôleur.
    """

    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    z_safe_m: float
    z_grasp_m: float
    z_release_m: float
    z_min_m: float
    z_max_m: float
    polygon_m: Optional[List[List[float]]] = None
    max_speed_scale: float = 0.2
    max_accel_scale: float = 0.2
    max_descent_m: float = 0.15
    max_retries: int = 2
    home_pose: Optional[Pose6D] = None
    safe_pose: Optional[Pose6D] = None
    base_frame: str = "base_link"

    # ------------------------------------------------------------ chargement

    @classmethod
    def from_config(cls, ws_cfg: dict, robot_cfg: Optional[dict] = None) -> "Workspace":
        """Construit depuis workspace.yaml (+ robot.yaml pour les poses)."""
        limits = ws_cfg["limits"]
        heights = ws_cfg["heights"]
        motion = ws_cfg.get("motion", {})
        polygon = ws_cfg.get("polygon_m")

        def _pose(cfg: Optional[dict]) -> Optional[Pose6D]:
            if not cfg:
                return None
            return Pose6D(
                x_m=float(cfg["x_m"]),
                y_m=float(cfg["y_m"]),
                z_m=float(cfg["z_m"]),
                roll_rad=float(cfg["roll_rad"]),
                pitch_rad=float(cfg["pitch_rad"]),
                yaw_rad=float(cfg["yaw_rad"]),
            )

        poses = ws_cfg.get("poses", {})
        ws = cls(
            x_min_m=float(limits["x_min_m"]),
            x_max_m=float(limits["x_max_m"]),
            y_min_m=float(limits["y_min_m"]),
            y_max_m=float(limits["y_max_m"]),
            z_min_m=float(limits["z_min_m"]),
            z_max_m=float(limits["z_max_m"]),
            z_safe_m=float(heights["z_safe_m"]),
            z_grasp_m=float(heights["z_grasp_m"]),
            z_release_m=float(heights["z_release_m"]),
            polygon_m=[[float(a), float(b)] for a, b in polygon] if polygon else None,
            max_speed_scale=float(motion.get("max_speed_scale", 0.2)),
            max_accel_scale=float(motion.get("max_accel_scale", 0.2)),
            max_descent_m=float(motion.get("max_descent_m", 0.15)),
            max_retries=int(motion.get("max_retries", 2)),
            home_pose=_pose(poses.get("home")),
            safe_pose=_pose(poses.get("safe")),
            base_frame=str(
                (robot_cfg or {}).get("base_frame", ws_cfg.get("base_frame", "base_link"))
            ),
        )
        ws.validate()
        return ws

    def validate(self) -> None:
        """Cohérence interne. Échoue tôt plutôt que devant le robot."""
        if self.x_min_m >= self.x_max_m or self.y_min_m >= self.y_max_m:
            raise WorkspaceViolation("Limites XY incohérentes (min >= max)")
        if self.z_min_m >= self.z_max_m:
            raise WorkspaceViolation("Limites Z incohérentes (z_min >= z_max)")
        for name, z in (
            ("z_safe_m", self.z_safe_m),
            ("z_grasp_m", self.z_grasp_m),
            ("z_release_m", self.z_release_m),
        ):
            if not (self.z_min_m <= z <= self.z_max_m):
                raise WorkspaceViolation(
                    f"{name}={z:.3f} m hors de [{self.z_min_m:.3f}, {self.z_max_m:.3f}]"
                )
        if self.z_safe_m <= self.z_grasp_m:
            raise WorkspaceViolation("z_safe_m doit être strictement au-dessus de z_grasp_m")
        if self.z_safe_m <= self.z_release_m:
            raise WorkspaceViolation("z_safe_m doit être strictement au-dessus de z_release_m")
        if self.z_safe_m - self.z_grasp_m > self.max_descent_m:
            raise WorkspaceViolation(
                f"Descente z_safe->z_grasp ({(self.z_safe_m - self.z_grasp_m)*1000:.0f} mm) "
                f"> max_descent_m ({self.max_descent_m*1000:.0f} mm)"
            )
        if not (0.0 < self.max_speed_scale <= 1.0):
            raise WorkspaceViolation("max_speed_scale doit être dans ]0, 1]")
        if not (0.0 < self.max_accel_scale <= 1.0):
            raise WorkspaceViolation("max_accel_scale doit être dans ]0, 1]")
        if self.max_retries < 0:
            raise WorkspaceViolation("max_retries doit être >= 0 (jamais de retry infini)")
        if self.polygon_m is not None and len(self.polygon_m) < 3:
            raise WorkspaceViolation("polygon_m doit contenir au moins 3 sommets")
        log.info(
            "Workspace OK dans %s: x[%.3f,%.3f] y[%.3f,%.3f] z_safe=%.3f z_grasp=%.3f z_release=%.3f",
            self.base_frame, self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m,
            self.z_safe_m, self.z_grasp_m, self.z_release_m,
        )

    # ------------------------------------------------------------ contrôles

    def contains_xy(self, x_m: float, y_m: float) -> bool:
        """Vrai si (x, y) est dans la boîte ET dans le polygone s'il existe."""
        in_box = (
            self.x_min_m <= x_m <= self.x_max_m and self.y_min_m <= y_m <= self.y_max_m
        )
        if not in_box:
            return False
        if self.polygon_m is not None:
            return point_in_polygon(x_m, y_m, self.polygon_m)
        return True

    def check_point(self, point: TablePoint) -> WorkspaceCheck:
        """Vérifie une cible XY issue de la vision."""
        if not (self.x_min_m <= point.x_m <= self.x_max_m):
            return WorkspaceCheck(
                False, "TARGET_OUT_OF_WORKSPACE",
                f"x={point.x_m:.4f} m hors de [{self.x_min_m:.4f}, {self.x_max_m:.4f}]",
            )
        if not (self.y_min_m <= point.y_m <= self.y_max_m):
            return WorkspaceCheck(
                False, "TARGET_OUT_OF_WORKSPACE",
                f"y={point.y_m:.4f} m hors de [{self.y_min_m:.4f}, {self.y_max_m:.4f}]",
            )
        if self.polygon_m is not None and not point_in_polygon(point.x_m, point.y_m, self.polygon_m):
            return WorkspaceCheck(
                False, "TARGET_OUT_OF_WORKSPACE",
                f"({point.x_m:.4f}, {point.y_m:.4f}) m hors du polygone autorisé",
            )
        return WorkspaceCheck(True, "OK", f"({point.x_m:.4f}, {point.y_m:.4f}) m atteignable")

    def check_pose(self, pose: Pose6D) -> WorkspaceCheck:
        """Vérifie une pose complète, Z compris."""
        xy = self.check_point(TablePoint(pose.x_m, pose.y_m))
        if not xy.ok:
            return xy
        if not (self.z_min_m <= pose.z_m <= self.z_max_m):
            return WorkspaceCheck(
                False, "Z_OUT_OF_LIMITS",
                f"z={pose.z_m:.4f} m hors de [{self.z_min_m:.4f}, {self.z_max_m:.4f}]",
            )
        return WorkspaceCheck(True, "OK", str(pose))

    def check_descent(self, z_from_m: float, z_to_m: float) -> WorkspaceCheck:
        """Vérifie qu'une descente verticale reste bornée et vers le bas."""
        if z_to_m > z_from_m:
            return WorkspaceCheck(False, "NOT_A_DESCENT", f"z_to={z_to_m:.4f} > z_from={z_from_m:.4f}")
        if not (self.z_min_m <= z_to_m <= self.z_max_m):
            return WorkspaceCheck(
                False, "Z_OUT_OF_LIMITS",
                f"z_to={z_to_m:.4f} m hors de [{self.z_min_m:.4f}, {self.z_max_m:.4f}]",
            )
        distance = z_from_m - z_to_m
        if distance > self.max_descent_m:
            return WorkspaceCheck(
                False, "DESCENT_TOO_LONG",
                f"{distance*1000:.1f} mm > max_descent_m {self.max_descent_m*1000:.1f} mm",
            )
        return WorkspaceCheck(True, "OK", f"descente de {distance*1000:.1f} mm")

    def clamp_speed(self, requested: float) -> float:
        """Borne un facteur de vitesse demandé par le plafond de sécurité."""
        value = max(0.01, min(float(requested), self.max_speed_scale))
        if value < requested:
            log.debug("Vitesse %.2f ramenée à %.2f (plafond de sécurité)", requested, value)
        return value

    def bounds(self) -> Tuple[float, float, float, float]:
        return self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m
