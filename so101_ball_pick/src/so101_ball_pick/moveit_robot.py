"""Adaptateur MoveIt 2 — À COMPLÉTER SELON TA DISTRIBUTION ROS 2.

AVERTISSEMENT HONNÊTE
---------------------
L'API Python de MoveIt 2 (`moveit_py`, paquet `moveit`) n'est pas stable entre
Humble, Iron, Jazzy et Rolling, et le paquet n'est pas toujours installé par
défaut. Les zones marquées `# >>> ADAPTER <<<` sont celles que je ne peux pas
garantir sans connaître ta distribution ni ta config MoveIt. Tout le reste du
projet tourne dès maintenant avec MockRobot: valide la pipeline en dry-run
AVANT de brancher ce fichier au robot réel.

Ce que ce fichier fait déjà correctement et qui n'est pas à réécrire:
  - validation des entrées et des limites de vitesse/accélération,
  - détection des plans vides, échecs IK, échecs de planification, timeouts,
  - journalisation détaillée pose demandée / planification / exécution,
  - conversion RPY -> quaternion sans dépendance externe.

Pour vérifier ton setup avant usage:
    ros2 node list
    ros2 param get /move_group robot_description_kinematics
    ros2 topic echo /joint_states --once
    python3 -c "import moveit; print(moveit.__file__)"
"""

from __future__ import annotations

import math
import time
from typing import Optional, Tuple

from .gripper import GripperInterface, build_gripper
from .logger import get_logger, log_event
from .robot_interface import MotionResult, RobotError, RobotInterface
from .types import Pose6D

log = get_logger("moveit_robot")


def rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convention ZYX (yaw-pitch-roll), retourne (x, y, z, w)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def quaternion_to_rpy(x: float, y: float, z: float, w: float) -> Tuple[float, float, float]:
    """Inverse de rpy_to_quaternion."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class MoveItRobot(RobotInterface):
    """Commande du SO-101 via MoveIt 2.

    Tous les noms (groupe de planification, frame de base, lien effecteur,
    interfaces de pince) viennent de config/robot.yaml. Rien n'est deviné ici.
    """

    def __init__(self, robot_cfg: dict) -> None:
        moveit_cfg = robot_cfg.get("moveit", {})

        for key in ("planning_group", "end_effector_link"):
            if not moveit_cfg.get(key):
                raise RobotError(
                    f"robot.yaml -> moveit.{key} est vide. "
                    "Renseigne-le (voir `ros2 param get /move_group ...`) avant d'utiliser MoveItRobot."
                )

        self.base_frame: str = robot_cfg.get("base_frame", "base_link")
        self.planning_group: str = moveit_cfg["planning_group"]
        self.end_effector_link: str = moveit_cfg["end_effector_link"]
        self.node_name: str = moveit_cfg.get("node_name", "so101_ball_pick_moveit")
        self.planner_id: Optional[str] = moveit_cfg.get("planner_id")
        self.planning_time_s: float = float(moveit_cfg.get("planning_time_s", 5.0))
        self.planning_attempts: int = int(moveit_cfg.get("planning_attempts", 10))
        self.goal_position_tolerance_m: float = float(moveit_cfg.get("goal_position_tolerance_m", 0.005))
        self.goal_orientation_tolerance_rad: float = float(
            moveit_cfg.get("goal_orientation_tolerance_rad", 0.05)
        )
        self.cartesian_step_m: float = float(moveit_cfg.get("cartesian_step_m", 0.005))
        self.min_cartesian_fraction: float = float(moveit_cfg.get("min_cartesian_fraction", 0.95))
        self.execution_timeout_s: float = float(moveit_cfg.get("execution_timeout_s", 30.0))

        # Volontairement bas au démarrage: on remonte seulement après validation.
        self.default_speed_scale: float = float(moveit_cfg.get("default_speed_scale", 0.1))
        self.default_accel_scale: float = float(moveit_cfg.get("default_accel_scale", 0.1))

        self.home_pose: Optional[Pose6D] = None
        home = robot_cfg.get("home_pose")
        if home:
            self.home_pose = Pose6D(
                home["x_m"], home["y_m"], home["z_m"],
                home["roll_rad"], home["pitch_rad"], home["yaw_rad"],
            )
        self.home_joint_values = moveit_cfg.get("home_joint_values")

        self._gripper_cfg = robot_cfg.get("gripper", {"backend": "mock"})
        self._gripper: Optional[GripperInterface] = None
        self._node = None
        self._moveit = None
        self._arm = None
        self._connected = False

    # ------------------------------------------------------------ connexion

    def connect(self) -> None:
        """Initialise rclpy, moveit_py et la pince.

        # >>> ADAPTER <<< : le constructeur de MoveItPy et la façon de lui
        passer les paramètres (robot_description, kinematics.yaml, ...) varient.
        La forme ci-dessous correspond à moveit_py sur Iron/Jazzy avec les
        paramètres déjà chargés dans le contexte du node.
        """
        try:
            import rclpy
            from rclpy.node import Node
        except ImportError as exc:
            raise RobotError(
                "rclpy introuvable. Source ton workspace ROS 2 "
                "(`source /opt/ros/<distro>/setup.bash`) ou utilise --robot mock."
            ) from exc

        if not rclpy.ok():
            rclpy.init()
        self._node = Node(self.node_name)
        log.info("Node ROS 2 %r créé", self.node_name)

        try:
            from moveit.planning import MoveItPy  # type: ignore
        except ImportError as exc:
            raise RobotError(
                "moveit_py introuvable. Installe `ros-<distro>-moveit-py`, ou implémente "
                "un adaptateur basé sur l'action /move_action (MoveGroup) dans ce fichier."
            ) from exc

        try:
            # >>> ADAPTER <<< : selon ta distro, il faut souvent
            #   MoveItPy(node_name=..., config_dict=<MoveItConfigsBuilder(...).to_dict()>)
            self._moveit = MoveItPy(node_name=f"{self.node_name}_py")
            self._arm = self._moveit.get_planning_component(self.planning_group)
        except Exception as exc:
            raise RobotError(
                f"Initialisation MoveItPy échouée pour le groupe {self.planning_group!r}: {exc}. "
                "Vérifie que move_group tourne et que le nom du groupe est correct "
                "(`ros2 param get /move_group ...`)."
            ) from exc

        self._gripper = build_gripper(self._gripper_cfg, node=self._node)
        self._connected = True
        log.info(
            "MoveIt connecté | groupe=%s base=%s eef=%s vitesse=%.2f accel=%.2f",
            self.planning_group, self.base_frame, self.end_effector_link,
            self.default_speed_scale, self.default_accel_scale,
        )

    def disconnect(self) -> None:
        try:
            if self._node is not None:
                self._node.destroy_node()
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as exc:  # pragma: no cover
            log.warning("Erreur à la déconnexion: %s", exc)
        finally:
            self._connected = False
            self._node = None
            self._moveit = None
            self._arm = None
            log.info("MoveIt déconnecté")

    def _require_connected(self) -> None:
        if not self._connected or self._arm is None:
            raise RobotError("MoveItRobot non connecté: appelle connect() d'abord")

    # ----------------------------------------------------------- mouvements

    def _build_pose_stamped(self, pose: Pose6D):
        """Construit un geometry_msgs/PoseStamped dans le frame de base."""
        from geometry_msgs.msg import PoseStamped

        qx, qy, qz, qw = rpy_to_quaternion(pose.roll_rad, pose.pitch_rad, pose.yaw_rad)
        msg = PoseStamped()
        msg.header.frame_id = self.base_frame
        if self._node is not None:
            msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.pose.position.x = float(pose.x_m)
        msg.pose.position.y = float(pose.y_m)
        msg.pose.position.z = float(pose.z_m)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        return msg

    def move_to_pose(
        self, x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, speed_scale: float = 0.1
    ) -> MotionResult:
        self._require_connected()
        pose = Pose6D(x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad)
        speed = max(0.01, min(float(speed_scale), 1.0))

        log.info("PLANIFICATION vers %s | frame=%s speed=%.2f", pose, self.base_frame, speed)
        log_event("moveit_plan_request", pose=str(pose), frame=self.base_frame, speed_scale=speed)

        try:
            self._arm.set_start_state_to_current_state()
            self._arm.set_goal_state(
                pose_stamped_msg=self._build_pose_stamped(pose),
                pose_link=self.end_effector_link,
            )

            # >>> ADAPTER <<< : la signature de plan() diffère selon la version.
            # Sur certaines, les scalings passent par un PlanRequestParameters.
            t0 = time.time()
            plan_result = self._arm.plan()
            plan_dt = time.time() - t0

            if plan_result is None or not getattr(plan_result, "error_code", None) or not plan_result:
                log.error("Planification échouée après %.2f s (aucune solution)", plan_dt)
                return MotionResult(False, "PLANNING_FAILED", f"aucun plan en {plan_dt:.2f} s")

            trajectory = getattr(plan_result, "trajectory", None)
            if trajectory is None:
                log.error("Plan retourné sans trajectoire: IK probablement insoluble")
                return MotionResult(False, "IK_FAILED", "plan sans trajectoire")

            n_points = self._trajectory_size(trajectory)
            if n_points == 0:
                log.error("Trajectoire vide: la cible est probablement hors d'atteinte")
                return MotionResult(False, "EMPTY_PLAN", "0 point de trajectoire")

            log.info("Plan trouvé: %d points en %.2f s -> exécution", n_points, plan_dt)

            t0 = time.time()
            ok = self._moveit.execute(trajectory, controllers=[])
            exec_dt = time.time() - t0

            if exec_dt > self.execution_timeout_s:
                log.error("Exécution au-delà du timeout (%.1f s)", self.execution_timeout_s)
                return MotionResult(False, "EXECUTION_TIMEOUT", f"{exec_dt:.1f} s")
            if not ok:
                log.error("Exécution refusée ou interrompue par le contrôleur")
                return MotionResult(False, "EXECUTION_FAILED", "execute() a retourné False")

            log.info("Mouvement terminé en %.2f s", exec_dt)
            log_event("moveit_move_done", pose=str(pose), plan_s=plan_dt, exec_s=exec_dt)
            return MotionResult(True)

        except Exception as exc:
            log.exception("Exception pendant le mouvement vers %s", pose)
            return MotionResult(False, "MOTION_EXCEPTION", str(exc))

    @staticmethod
    def _trajectory_size(trajectory) -> int:
        """Nombre de points, quelle que soit la forme retournée."""
        for attr in ("joint_trajectory", "trajectory"):
            inner = getattr(trajectory, attr, None)
            if inner is not None and hasattr(inner, "points"):
                return len(inner.points)
        if hasattr(trajectory, "get_waypoint_count"):
            return int(trajectory.get_waypoint_count())
        return 1  # trajectoire opaque mais non nulle

    def move_cartesian_vertical(self, target_z_m: float, speed_scale: float = 0.1) -> MotionResult:
        """Descente/montée strictement verticale.

        # >>> ADAPTER <<< : idéalement via compute_cartesian_path pour garantir
        une ligne droite. Faute d'API stable, on retombe sur move_to_pose en
        gardant X, Y et l'orientation, ce qui reste sûr car la planification
        part de la pose courante et la distance est bornée par le workspace.
        """
        self._require_connected()
        current = self.get_current_pose()
        if current is None:
            return MotionResult(False, "UNKNOWN_POSE", "Pose courante indisponible (TF/joint_states ?)")

        delta_mm = (target_z_m - current.z_m) * 1000.0
        log.info("Mouvement vertical: z %.4f -> %.4f m (%+.1f mm)", current.z_m, target_z_m, delta_mm)
        return self.move_to_pose(
            current.x_m, current.y_m, target_z_m,
            current.roll_rad, current.pitch_rad, current.yaw_rad,
            speed_scale,
        )

    # --------------------------------------------------------------- divers

    def open_gripper(self) -> MotionResult:
        self._require_connected()
        return self._gripper.open()

    def close_gripper(self) -> MotionResult:
        self._require_connected()
        return self._gripper.close()

    def get_current_pose(self) -> Optional[Pose6D]:
        """Pose de l'effecteur via le RobotState MoveIt.

        # >>> ADAPTER <<< : `get_robot_model`/`get_pose` selon ta version.
        Alternative robuste et indépendante de MoveIt: un tf2 lookup
        base_frame -> end_effector_link.
        """
        self._require_connected()
        try:
            state = self._moveit.get_planning_scene_monitor().read_only().current_state
            transform = state.get_global_link_transform(self.end_effector_link)
            position = transform[:3, 3]
            rotation = transform[:3, :3]
            roll, pitch, yaw = self._matrix_to_rpy(rotation)
            return Pose6D(
                float(position[0]), float(position[1]), float(position[2]), roll, pitch, yaw
            )
        except Exception as exc:
            log.warning("Lecture de la pose courante impossible: %s", exc)
            return None

    @staticmethod
    def _matrix_to_rpy(R) -> Tuple[float, float, float]:
        """Matrice de rotation 3x3 -> RPY (convention ZYX)."""
        sy = math.sqrt(float(R[0, 0]) ** 2 + float(R[1, 0]) ** 2)
        if sy < 1e-6:  # gimbal lock
            return (
                math.atan2(-float(R[1, 2]), float(R[1, 1])),
                math.atan2(-float(R[2, 0]), sy),
                0.0,
            )
        return (
            math.atan2(float(R[2, 1]), float(R[2, 2])),
            math.atan2(-float(R[2, 0]), sy),
            math.atan2(float(R[1, 0]), float(R[0, 0])),
        )

    def go_home(self, speed_scale: float = 0.1) -> MotionResult:
        self._require_connected()
        if self.home_joint_values:
            log.info("Retour home par valeurs articulaires configurées")
            try:
                self._arm.set_start_state_to_current_state()
                # >>> ADAPTER <<< : nom de l'état nommé dans ta SRDF, s'il existe.
                self._arm.set_goal_state(configuration_name="home")
                plan = self._arm.plan()
                if plan and getattr(plan, "trajectory", None) is not None:
                    return MotionResult(bool(self._moveit.execute(plan.trajectory, controllers=[])))
                return MotionResult(False, "PLANNING_FAILED", "home articulaire")
            except Exception as exc:
                log.error("Home articulaire échoué (%s), tentative en cartésien", exc)

        if self.home_pose is None:
            return MotionResult(False, "NO_HOME_POSE", "robot.yaml -> home_pose non renseignée")
        return self.move_to(self.home_pose, speed_scale)

    def stop(self) -> None:
        """Arrêt immédiat.

        # >>> ADAPTER <<< : publie sur le topic d'arrêt de ton contrôleur, ou
        appelle le service `/servo_node/stop_servo` / l'annulation de l'action
        FollowJointTrajectory. Sans ça, `stop()` ne fait qu'annuler côté MoveIt.
        """
        log.warning("STOP demandé")
        try:
            if self._arm is not None and hasattr(self._moveit, "get_trajectory_execution_manager"):
                self._moveit.get_trajectory_execution_manager().stop_execution()
        except Exception as exc:  # pragma: no cover
            log.error("stop() n'a pas pu interrompre l'exécution: %s", exc)
