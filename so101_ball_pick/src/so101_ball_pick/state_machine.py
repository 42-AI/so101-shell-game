"""Machine à états du cycle pick-and-place.

Séquence explicite, sans raccourci:
   1. ouvrir pince
   2. aller à (x_balle, y_balle, z_safe)
   3. descendre verticalement à z_grasp
   4. fermer pince
   5. attendre (grasp_settle_s)
   6. remonter verticalement à z_safe
   7. vérifier la prise
   8. aller à (x_carre, y_carre, z_safe)
   9. descendre verticalement à z_release
  10. ouvrir pince
  11. attendre (release_settle_s)
  12. remonter verticalement à z_safe
  13. vérifier le dépôt

Règles de sécurité appliquées ici et non ailleurs:
  - tout déplacement XY se fait à z_safe, jamais à une autre hauteur;
  - toute descente est verticale, lente, et bornée par workspace.max_descent_m;
  - en cas d'échec on repasse par une pose sûre AVANT tout autre chose;
  - le nombre de tentatives est fini (workspace.max_retries).
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Callable, Optional, Tuple

import numpy as np

from .ball_detector import BallDetector, TemporalStabilizer
from .camera import CameraSource
from .homography import pixel_to_table
from .logger import get_logger, log_event
from .robot_interface import MotionResult, RobotInterface
from .types import CycleResult, FailureReason, Pose6D, TablePoint, VerificationStatus
from .verifier import VerifierInterface
from .workspace import Workspace

log = get_logger("state_machine")


class State(str, Enum):
    IDLE = "IDLE"
    DETECT = "DETECT"
    VALIDATE_TARGET = "VALIDATE_TARGET"
    APPROACH_BALL = "APPROACH_BALL"
    DESCEND_GRASP = "DESCEND_GRASP"
    CLOSE_GRIPPER = "CLOSE_GRIPPER"
    LIFT_AFTER_GRASP = "LIFT_AFTER_GRASP"
    VERIFY_GRASP = "VERIFY_GRASP"
    APPROACH_TARGET = "APPROACH_TARGET"
    DESCEND_RELEASE = "DESCEND_RELEASE"
    OPEN_GRIPPER = "OPEN_GRIPPER"
    LIFT_AFTER_RELEASE = "LIFT_AFTER_RELEASE"
    VERIFY_PLACE = "VERIFY_PLACE"
    RECOVER = "RECOVER"
    DONE = "DONE"
    ABORTED = "ABORTED"


class PickPlaceConfig:
    """Paramètres du cycle, issus de pick_place.yaml."""

    def __init__(self, cfg: dict) -> None:
        grasp = cfg["grasp_orientation"]
        release = cfg["release_orientation"]
        target = cfg["target_square"]
        timing = cfg.get("timing", {})
        detection = cfg.get("detection", {})

        # Aucune orientation par défaut n'est inventée: elles viennent du YAML,
        # car ce qui marche sur un montage ne marche pas sur un autre.
        self.grasp_rpy: Tuple[float, float, float] = (
            float(grasp["roll_rad"]), float(grasp["pitch_rad"]), float(grasp["yaw_rad"]),
        )
        self.release_rpy: Tuple[float, float, float] = (
            float(release["roll_rad"]), float(release["pitch_rad"]), float(release["yaw_rad"]),
        )
        self.target_xy = TablePoint(float(target["x_m"]), float(target["y_m"]))
        self.target_source = str(target.get("source", "static"))

        self.grasp_settle_s = float(timing.get("grasp_settle_s", 0.8))
        self.release_settle_s = float(timing.get("release_settle_s", 0.6))
        self.pre_detect_settle_s = float(timing.get("pre_detect_settle_s", 0.3))
        self.approach_speed = float(timing.get("approach_speed_scale", 0.15))
        self.descent_speed = float(timing.get("descent_speed_scale", 0.05))
        self.lift_speed = float(timing.get("lift_speed_scale", 0.08))

        self.detect_timeout_s = float(detection.get("timeout_s", 5.0))
        self.accept_uncertain_grasp = bool(cfg.get("accept_uncertain_grasp", False))


class PickPlaceStateMachine:
    """Orchestrateur du cycle. Ne parle au robot que via RobotInterface."""

    def __init__(
        self,
        camera: CameraSource,
        detector: BallDetector,
        stabilizer: TemporalStabilizer,
        homography: np.ndarray,
        workspace: Workspace,
        robot: RobotInterface,
        verifier: Optional[VerifierInterface],
        config: PickPlaceConfig,
        dry_run: bool = False,
        target_provider: Optional[Callable[[], TablePoint]] = None,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.stabilizer = stabilizer
        self.H = homography
        self.ws = workspace
        self.robot = robot
        self.verifier = verifier
        self.cfg = config
        self.dry_run = dry_run
        # Point d'extension: en V2, un détecteur ArUco/AprilTag fournira la
        # position du carré à chaud sans rien changer ici.
        self.target_provider = target_provider

        self.state = State.IDLE
        self._ball_uv: Optional[Tuple[float, float]] = None
        self._ball_xy: Optional[TablePoint] = None

    # ---------------------------------------------------------------- outils

    def _set_state(self, state: State) -> None:
        log.info("ÉTAT: %s -> %s", self.state.value, state.value)
        log_event("state_transition", frm=self.state.value, to=state.value)
        self.state = state

    def _fail(self, reason: FailureReason, message: str) -> CycleResult:
        log.error("%s: %s", reason.value, message)
        log_event("cycle_failed", reason=reason.value, message=message)
        return CycleResult(success=False, reason=reason, ball_xy=self._ball_xy, message=message)

    def _target_xy(self) -> TablePoint:
        """Position du carré: statique en V1, dynamique via provider en V2."""
        if self.target_provider is not None:
            point = self.target_provider()
            log.info("Carré cible fourni dynamiquement: (%.4f, %.4f) m", point.x_m, point.y_m)
            return point
        return self.cfg.target_xy

    # ------------------------------------------------------------- détection

    def detect_ball(self) -> Optional[Tuple[float, float]]:
        """Détecte et stabilise la balle. Retourne (u, v) px ou None."""
        self.stabilizer.reset()
        deadline = time.time() + self.cfg.detect_timeout_s
        time.sleep(self.cfg.pre_detect_settle_s)

        last_reason = "TIMEOUT"
        while time.time() < deadline:
            frame, ts = self.camera.read()
            det = self.detector.detect(frame, ts)
            self.stabilizer.push(det)
            stable = self.stabilizer.result()
            if stable.ok:
                log.info(
                    "Balle stable: (%.1f, %.1f) px  r=%.1f px  std=(%.2f, %.2f) px  n=%d",
                    stable.u_px, stable.v_px, stable.radius_px,
                    stable.std_u_px, stable.std_v_px, stable.n_samples,
                )
                log_event("ball_detected", u_px=stable.u_px, v_px=stable.v_px,
                          radius_px=stable.radius_px, n=stable.n_samples)
                return (stable.u_px, stable.v_px)
            last_reason = stable.reason

        log.warning("Détection non stabilisée avant timeout: %s", last_reason)
        return None

    # ------------------------------------------------------- primitives sûres

    def _move_xy_at_safe_z(self, x_m: float, y_m: float, rpy, label: str) -> MotionResult:
        """Tout déplacement XY passe par ici, donc toujours à z_safe."""
        pose = Pose6D(x_m, y_m, self.ws.z_safe_m, *rpy)
        check = self.ws.check_pose(pose)
        if not check.ok:
            return MotionResult(False, check.code, check.detail)

        log.info("%s -> %s", label, pose)
        if self.dry_run:
            log.info("[DRY-RUN] move_to_pose non envoyé")
            return MotionResult(True, "DRY_RUN")
        return self.robot.move_to(pose, self.ws.clamp_speed(self.cfg.approach_speed))

    def _descend_to(self, z_target_m: float, label: str) -> MotionResult:
        """Descente verticale lente et bornée."""
        check = self.ws.check_descent(self.ws.z_safe_m, z_target_m)
        if not check.ok:
            return MotionResult(False, check.code, check.detail)

        log.info("%s: descente verticale vers z=%.4f m (%s)", label, z_target_m, check.detail)
        if self.dry_run:
            log.info("[DRY-RUN] move_cartesian_vertical non envoyé")
            return MotionResult(True, "DRY_RUN")
        return self.robot.move_cartesian_vertical(
            z_target_m, self.ws.clamp_speed(self.cfg.descent_speed)
        )

    def _lift_to_safe(self, label: str) -> MotionResult:
        log.info("%s: remontée verticale vers z_safe=%.4f m", label, self.ws.z_safe_m)
        if self.dry_run:
            log.info("[DRY-RUN] remontée non envoyée")
            return MotionResult(True, "DRY_RUN")
        return self.robot.move_cartesian_vertical(
            self.ws.z_safe_m, self.ws.clamp_speed(self.cfg.lift_speed)
        )

    def _gripper(self, action: str) -> MotionResult:
        log.info("Pince: %s", action)
        if self.dry_run:
            return MotionResult(True, "DRY_RUN")
        return self.robot.open_gripper() if action == "open" else self.robot.close_gripper()

    def recover_to_safe(self) -> bool:
        """Retour vers une pose sûre. Retourne False si il faut s'arrêter net.

        On ne tente une récupération que si elle est elle-même sûre: on remonte
        d'abord verticalement, et seulement ensuite on se déplace en XY.
        """
        self._set_state(State.RECOVER)
        if self.dry_run:
            log.info("[DRY-RUN] récupération simulée")
            return True

        lift = self.robot.move_cartesian_vertical(
            self.ws.z_safe_m, self.ws.clamp_speed(self.cfg.lift_speed)
        )
        if not lift.ok:
            # Remonter est impossible: se déplacer en XY risquerait de traîner
            # l'effecteur sur la table. On stoppe.
            log.critical("Remontée impossible (%s): STOP, intervention manuelle requise", lift.code)
            self.robot.stop()
            return False

        safe = self.ws.safe_pose or self.ws.home_pose
        if safe is None:
            log.warning("Aucune pose safe/home configurée: on reste à z_safe")
            return True

        result = self.robot.move_to(safe, self.ws.clamp_speed(self.cfg.approach_speed))
        if not result.ok:
            log.error("Retour à la pose sûre échoué (%s): STOP", result.code)
            self.robot.stop()
            return False
        log.info("Pose sûre atteinte")
        return True

    # ----------------------------------------------------------------- cycle

    def run_cycle(self) -> CycleResult:
        """Exécute UN cycle complet. Ne relance jamais tout seul."""
        self._ball_uv = None
        self._ball_xy = None
        log_event("cycle_start", dry_run=self.dry_run)

        # 1. Pince ouverte avant toute approche.
        self._set_state(State.DETECT)
        result = self._gripper("open")
        if not result.ok:
            return self._fail(FailureReason.MOTION_FAILED, f"open_gripper: {result.code} {result.detail}")

        # 2. Détection.
        uv = self.detect_ball()
        if uv is None:
            return self._fail(FailureReason.NO_BALL_DETECTED, "Aucune détection stable de la balle")
        self._ball_uv = uv

        # 3. Pixel -> table, puis validation workspace AVANT toute commande.
        self._set_state(State.VALIDATE_TARGET)
        ball_xy = pixel_to_table(self.H, uv[0], uv[1])
        self._ball_xy = ball_xy
        log.info("Balle: (%.1f, %.1f) px -> (%.4f, %.4f) m dans %s",
                 uv[0], uv[1], ball_xy.x_m, ball_xy.y_m, self.ws.base_frame)

        check = self.ws.check_point(ball_xy)
        if not check.ok:
            log_event("target_rejected", code=check.code, detail=check.detail)
            return self._fail(FailureReason.TARGET_OUT_OF_WORKSPACE, check.detail)

        target_xy = self._target_xy()
        target_check = self.ws.check_point(target_xy)
        if not target_check.ok:
            return self._fail(
                FailureReason.TARGET_OUT_OF_WORKSPACE, f"Carré cible inatteignable: {target_check.detail}"
            )

        # 4. Approche au-dessus de la balle, à z_safe.
        self._set_state(State.APPROACH_BALL)
        result = self._move_xy_at_safe_z(ball_xy.x_m, ball_xy.y_m, self.cfg.grasp_rpy, "Approche balle")
        if not result.ok:
            self.recover_to_safe()
            return self._fail(FailureReason.MOTION_FAILED, f"approche balle: {result.code} {result.detail}")

        # 5. Descente de saisie.
        self._set_state(State.DESCEND_GRASP)
        result = self._descend_to(self.ws.z_grasp_m, "Saisie")
        if not result.ok:
            self.recover_to_safe()
            return self._fail(FailureReason.MOTION_FAILED, f"descente saisie: {result.code} {result.detail}")

        # 6. Fermeture + stabilisation mécanique.
        self._set_state(State.CLOSE_GRIPPER)
        result = self._gripper("close")
        if not result.ok:
            self.recover_to_safe()
            return self._fail(FailureReason.MOTION_FAILED, f"close_gripper: {result.code}")
        time.sleep(self.cfg.grasp_settle_s)

        # 7. Remontée.
        self._set_state(State.LIFT_AFTER_GRASP)
        result = self._lift_to_safe("Après saisie")
        if not result.ok:
            self.robot.stop()
            return self._fail(FailureReason.MOTION_FAILED, f"remontée: {result.code} {result.detail}")

        # 8. Vérification de la prise.
        self._set_state(State.VERIFY_GRASP)
        grasp_status = VerificationStatus.UNCERTAIN
        if self.verifier is not None and not self.dry_run:
            outcome = self.verifier.verify_grasp(uv)
            grasp_status = outcome.status
            if grasp_status is VerificationStatus.FAILED:
                # Prise ratée: on ne va PAS vers le carré, et on ne réessaie pas
                # ici. On repasse par une pose sûre et on rend la main.
                self.recover_to_safe()
                return CycleResult(
                    success=False, reason=FailureReason.GRASP_NOT_VERIFIED,
                    grasp_check=grasp_status, ball_xy=ball_xy, message=outcome.detail,
                )
            if grasp_status is VerificationStatus.UNCERTAIN and not self.cfg.accept_uncertain_grasp:
                self.recover_to_safe()
                return CycleResult(
                    success=False, reason=FailureReason.GRASP_NOT_VERIFIED,
                    grasp_check=grasp_status, ball_xy=ball_xy,
                    message=f"Prise incertaine et accept_uncertain_grasp=false — {outcome.detail}",
                )
        else:
            log.warning("Vérification de prise sautée (dry-run ou pas de vérificateur)")

        # 9. Transport vers le carré, à z_safe.
        self._set_state(State.APPROACH_TARGET)
        result = self._move_xy_at_safe_z(
            target_xy.x_m, target_xy.y_m, self.cfg.release_rpy, "Approche carré"
        )
        if not result.ok:
            self.recover_to_safe()
            return self._fail(FailureReason.MOTION_FAILED, f"approche carré: {result.code} {result.detail}")

        # 10. Descente de dépôt.
        self._set_state(State.DESCEND_RELEASE)
        result = self._descend_to(self.ws.z_release_m, "Dépôt")
        if not result.ok:
            self.recover_to_safe()
            return self._fail(FailureReason.MOTION_FAILED, f"descente dépôt: {result.code} {result.detail}")

        # 11. Ouverture + stabilisation.
        self._set_state(State.OPEN_GRIPPER)
        result = self._gripper("open")
        if not result.ok:
            self.recover_to_safe()
            return self._fail(FailureReason.MOTION_FAILED, f"open_gripper: {result.code}")
        time.sleep(self.cfg.release_settle_s)

        # 12. Retrait.
        self._set_state(State.LIFT_AFTER_RELEASE)
        result = self._lift_to_safe("Après dépôt")
        if not result.ok:
            self.robot.stop()
            return self._fail(FailureReason.MOTION_FAILED, f"remontée: {result.code} {result.detail}")

        # 13. Vérification du dépôt, une fois le bras retiré.
        self._set_state(State.VERIFY_PLACE)
        place_status = VerificationStatus.UNCERTAIN
        if self.verifier is not None and not self.dry_run:
            # Éloigner l'effecteur du carré avant de regarder, sinon il masque
            # la zone et la vérification renverra UNCERTAIN à tort.
            safe = self.ws.safe_pose or self.ws.home_pose
            if safe is not None:
                self.robot.move_to(safe, self.ws.clamp_speed(self.cfg.approach_speed))
            outcome = self.verifier.verify_place()
            place_status = outcome.status
            if place_status is not VerificationStatus.VERIFIED:
                self._set_state(State.DONE)
                return CycleResult(
                    success=False, reason=FailureReason.PLACE_NOT_VERIFIED,
                    grasp_check=grasp_status, place_check=place_status,
                    ball_xy=ball_xy, message=outcome.detail,
                )

        self._set_state(State.DONE)
        log_event("cycle_success", ball_x_m=ball_xy.x_m, ball_y_m=ball_xy.y_m)
        return CycleResult(
            success=True, reason=FailureReason.NONE,
            grasp_check=grasp_status, place_check=place_status,
            ball_xy=ball_xy, message="Cycle terminé",
        )

    def run(self, max_cycles: int = 1) -> list:
        """Enchaîne au plus `max_cycles` cycles. Jamais de boucle infinie.

        `workspace.max_retries` borne les reprises après échec: une fois épuisé,
        on s'arrête et on rend la main à l'opérateur.
        """
        if max_cycles < 1:
            raise ValueError("max_cycles doit être >= 1")

        results, retries = [], 0
        for i in range(max_cycles):
            log.info("=== Cycle %d/%d ===", i + 1, max_cycles)
            result = self.run_cycle()
            results.append(result)

            if result.success:
                retries = 0
                continue

            retries += 1
            if retries > self.ws.max_retries:
                log.error(
                    "Nombre maximal de tentatives atteint (%d): arrêt de la séquence.",
                    self.ws.max_retries,
                )
                self._set_state(State.ABORTED)
                break

            log.warning("Échec (%s), tentative %d/%d après retour en pose sûre",
                        result.reason.value, retries, self.ws.max_retries)
            if not self.recover_to_safe():
                self._set_state(State.ABORTED)
                break

        return results
