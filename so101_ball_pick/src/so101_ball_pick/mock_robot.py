"""Robot simulé: journalise chaque commande, ne bouge rien.

Sert à deux choses:
  1. exécuter toute la pipeline sans robot branché;
  2. implémenter le mode dry-run (`--dry-run`) de run_pick_place.py.
"""

from __future__ import annotations

import time
from typing import List, Optional

from .logger import get_logger, log_event
from .robot_interface import MotionResult, RobotInterface
from .types import Pose6D

log = get_logger("mock_robot")


class MockRobot(RobotInterface):
    """Implémentation sans matériel.

    Args:
        home_pose: pose retournée par go_home() et pose initiale.
        motion_delay_s: pause simulant la durée d'un mouvement (0 = instantané).
        fail_on: liste de noms de méthodes à faire échouer, pour tester les
            chemins d'erreur de la machine à états sans casser de matériel.
    """

    def __init__(
        self,
        home_pose: Optional[Pose6D] = None,
        motion_delay_s: float = 0.0,
        fail_on: Optional[List[str]] = None,
    ) -> None:
        self.home_pose = home_pose or Pose6D(0.20, 0.0, 0.15, 3.14159, 0.0, 0.0)
        self.motion_delay_s = float(motion_delay_s)
        self.fail_on = set(fail_on or [])
        self._connected = False
        self._pose: Optional[Pose6D] = None
        self._gripper_open = True
        self.history: List[str] = []

    # -------------------------------------------------------------- interne

    def _record(self, line: str) -> None:
        self.history.append(line)
        log.info("[MOCK] %s", line)

    def _require_connected(self) -> Optional[MotionResult]:
        if not self._connected:
            return MotionResult(False, "NOT_CONNECTED", "connect() n'a pas été appelé")
        return None

    def _maybe_fail(self, name: str) -> Optional[MotionResult]:
        if name in self.fail_on:
            self._record(f"{name} -> ÉCHEC SIMULÉ")
            return MotionResult(False, "SIMULATED_FAILURE", f"{name} forcé en échec")
        return None

    def _first_error(self, name: str) -> Optional[MotionResult]:
        """Premier problème bloquant, ou None.

        Attention: MotionResult.__bool__ suit `.ok`, donc un résultat d'échec
        est falsy. On teste toujours `is not None`, jamais la véracité.
        """
        for check in (self._require_connected(), self._maybe_fail(name)):
            if check is not None:
                return check
        return None

    def _sleep(self) -> None:
        if self.motion_delay_s > 0:
            time.sleep(self.motion_delay_s)

    # ------------------------------------------------------------ interface

    def connect(self) -> None:
        self._connected = True
        self._pose = self.home_pose
        self._record(f"connect() -> pose initiale {self.home_pose}")

    def disconnect(self) -> None:
        self._connected = False
        self._record("disconnect()")

    def move_to_pose(
        self, x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, speed_scale: float = 0.2
    ) -> MotionResult:
        err = self._first_error("move_to_pose")
        if err is not None:
            return err
        target = Pose6D(x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad)
        self._record(f"move_to_pose {target} speed={speed_scale:.2f}")
        log_event("mock_move_to_pose", pose=str(target), speed_scale=speed_scale)
        self._sleep()
        self._pose = target
        return MotionResult(True)

    def move_cartesian_vertical(self, target_z_m: float, speed_scale: float = 0.1) -> MotionResult:
        err = self._first_error("move_cartesian_vertical")
        if err is not None:
            return err
        if self._pose is None:
            return MotionResult(False, "UNKNOWN_POSE", "Pose courante inconnue")
        delta_mm = (target_z_m - self._pose.z_m) * 1000.0
        self._record(
            f"move_cartesian_vertical z={target_z_m:.4f} m (delta {delta_mm:+.1f} mm) "
            f"speed={speed_scale:.2f}"
        )
        log_event("mock_move_vertical", target_z_m=target_z_m, speed_scale=speed_scale)
        self._sleep()
        self._pose = self._pose.with_z(target_z_m)
        return MotionResult(True)

    def open_gripper(self) -> MotionResult:
        err = self._first_error("open_gripper")
        if err is not None:
            return err
        self._gripper_open = True
        self._record("open_gripper()")
        self._sleep()
        return MotionResult(True)

    def close_gripper(self) -> MotionResult:
        err = self._first_error("close_gripper")
        if err is not None:
            return err
        self._gripper_open = False
        self._record("close_gripper()")
        self._sleep()
        return MotionResult(True)

    def get_current_pose(self) -> Optional[Pose6D]:
        return self._pose

    def go_home(self, speed_scale: float = 0.2) -> MotionResult:
        err = self._first_error("go_home")
        if err is not None:
            return err
        self._record(f"go_home() -> {self.home_pose}")
        self._sleep()
        self._pose = self.home_pose
        return MotionResult(True)

    def stop(self) -> None:
        self._record("stop()")

    @property
    def gripper_is_open(self) -> bool:
        return self._gripper_open
