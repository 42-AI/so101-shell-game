"""Abstraction pince, séparée du bras.

Le SO-101 n'expose pas la même chose selon le stack utilisé: un contrôleur de
trajectoire mono-joint, un GripperCommand action, un service maison, ou un
appel direct au driver LeRobot. On isole donc la pince derrière une interface,
et on choisit l'implémentation via `robot.yaml -> gripper.backend`.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Optional

from .logger import get_logger
from .robot_interface import MotionResult

log = get_logger("gripper")


class GripperInterface(ABC):
    """Commande de pince en position normalisée."""

    @abstractmethod
    def open(self) -> MotionResult: ...

    @abstractmethod
    def close(self) -> MotionResult: ...

    @abstractmethod
    def set_position(self, value: float) -> MotionResult:
        """`value` en unités du joint (rad ou m selon ton URDF)."""

    def is_holding(self) -> Optional[bool]:
        """Retour d'effort/position si disponible, sinon None.

        Le SO-101 n'a pas de capteur d'effort dédié: par défaut on renvoie None
        et la vérification de prise se fait visuellement (voir verifier.py).
        """
        return None


class MockGripper(GripperInterface):
    """Pince simulée."""

    def __init__(self, open_value: float = 0.04, closed_value: float = 0.0) -> None:
        self.open_value = open_value
        self.closed_value = closed_value
        self.position = open_value

    def open(self) -> MotionResult:
        self.position = self.open_value
        log.info("[MOCK] gripper open -> %.4f", self.position)
        return MotionResult(True)

    def close(self) -> MotionResult:
        self.position = self.closed_value
        log.info("[MOCK] gripper close -> %.4f", self.position)
        return MotionResult(True)

    def set_position(self, value: float) -> MotionResult:
        self.position = float(value)
        log.info("[MOCK] gripper set -> %.4f", self.position)
        return MotionResult(True)


class JointTrajectoryGripper(GripperInterface):
    """Pince pilotée par un joint_trajectory_controller ROS 2.

    ==================== À ADAPTER À TON SETUP ====================
    Cette classe suppose un `control_msgs/action/FollowJointTrajectory` sur
    l'action name configuré, avec UN joint de pince. Je ne connais ni le nom
    exact de ton action, ni celui du joint, ni les valeurs ouvert/fermé:
    remplis `gripper:` dans config/robot.yaml.

    Vérifie avec:
        ros2 action list -t | grep -i gripper
        ros2 control list_controllers
    ===============================================================
    """

    def __init__(
        self,
        node,
        action_name: str,
        joint_name: str,
        open_value: float,
        closed_value: float,
        move_time_s: float = 1.0,
        settle_time_s: float = 0.3,
        timeout_s: float = 5.0,
    ) -> None:
        self._node = node
        self.action_name = action_name
        self.joint_name = joint_name
        self.open_value = float(open_value)
        self.closed_value = float(closed_value)
        self.move_time_s = float(move_time_s)
        self.settle_time_s = float(settle_time_s)
        self.timeout_s = float(timeout_s)
        self._client = None

    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from control_msgs.action import FollowJointTrajectory
            from rclpy.action import ActionClient
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "control_msgs/rclpy indisponible: source ton workspace ROS 2, "
                "ou utilise gripper.backend: mock."
            ) from exc

        self._client = ActionClient(self._node, FollowJointTrajectory, self.action_name)
        if not self._client.wait_for_server(timeout_sec=self.timeout_s):
            raise RuntimeError(
                f"Action de pince indisponible: {self.action_name!r}. "
                "Vérifie `ros2 action list` et corrige robot.yaml."
            )
        return self._client

    def set_position(self, value: float) -> MotionResult:
        try:
            import rclpy
            from builtin_interfaces.msg import Duration
            from control_msgs.action import FollowJointTrajectory
            from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

            client = self._ensure_client()

            point = JointTrajectoryPoint()
            point.positions = [float(value)]
            point.time_from_start = Duration(
                sec=int(self.move_time_s),
                nanosec=int((self.move_time_s % 1.0) * 1e9),
            )

            traj = JointTrajectory()
            traj.joint_names = [self.joint_name]
            traj.points = [point]

            goal = FollowJointTrajectory.Goal()
            goal.trajectory = traj

            log.info("Pince -> %.4f via %s", value, self.action_name)
            future = client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=self.timeout_s)
            handle = future.result()
            if handle is None or not handle.accepted:
                return MotionResult(False, "GRIPPER_GOAL_REJECTED", self.action_name)

            result_future = handle.get_result_async()
            rclpy.spin_until_future_complete(self._node, result_future, timeout_sec=self.timeout_s)
            if result_future.result() is None:
                return MotionResult(False, "GRIPPER_TIMEOUT", f"{self.timeout_s:.1f} s")

            time.sleep(self.settle_time_s)
            return MotionResult(True)
        except Exception as exc:  # pragma: no cover - dépend du runtime ROS
            log.error("Commande pince échouée: %s", exc)
            return MotionResult(False, "GRIPPER_ERROR", str(exc))

    def open(self) -> MotionResult:
        return self.set_position(self.open_value)

    def close(self) -> MotionResult:
        return self.set_position(self.closed_value)


def build_gripper(cfg: dict, node=None) -> GripperInterface:
    """Fabrique une pince depuis la section `gripper:` de robot.yaml."""
    backend = str(cfg.get("backend", "mock")).lower()
    if backend == "mock":
        return MockGripper(
            open_value=float(cfg.get("open_value", 0.04)),
            closed_value=float(cfg.get("closed_value", 0.0)),
        )
    if backend == "joint_trajectory":
        if node is None:
            raise ValueError("JointTrajectoryGripper nécessite un node rclpy")
        return JointTrajectoryGripper(
            node=node,
            action_name=cfg["action_name"],
            joint_name=cfg["joint_name"],
            open_value=float(cfg["open_value"]),
            closed_value=float(cfg["closed_value"]),
            move_time_s=float(cfg.get("move_time_s", 1.0)),
            settle_time_s=float(cfg.get("settle_time_s", 0.3)),
            timeout_s=float(cfg.get("timeout_s", 5.0)),
        )
    raise ValueError(f"gripper.backend inconnu: {backend!r} (attendu: mock | joint_trajectory)")
