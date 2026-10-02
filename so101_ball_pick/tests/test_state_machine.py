"""Tests d'intégration du cycle: caméra factice + MockRobot, aucun matériel.

Ils vérifient surtout les CHEMINS D'ÉCHEC, qui sont ceux qui protègent le
robot: cible hors zone, prise ratée, mouvement refusé, retries bornés.
"""

import cv2
import numpy as np
import pytest

from so101_ball_pick.ball_detector import BallDetector, DetectorConfig, HsvRange, TemporalStabilizer
from so101_ball_pick.camera import CameraSource
from so101_ball_pick.homography import fit_homography
from so101_ball_pick.mock_robot import MockRobot
from so101_ball_pick.state_machine import PickPlaceConfig, PickPlaceStateMachine, State
from so101_ball_pick.types import FailureReason, Pose6D, TablePoint, VerificationStatus
from so101_ball_pick.verifier import VerificationOutcome, VerifierInterface
from so101_ball_pick.workspace import Workspace

WIDTH, HEIGHT = 640, 480


class FakeCamera(CameraSource):
    """Caméra synthétique: dessine une balle rouge à une position imposée."""

    def __init__(self, ball_uv=(320, 240), radius=25, present=True):
        self.ball_uv = ball_uv
        self.radius = radius
        self.present = present
        self.n_reads = 0
        self._t = 0.0

    def open(self):
        pass

    def close(self):
        pass

    def read(self):
        self.n_reads += 1
        self._t += 1.0 / 30.0
        frame = np.full((HEIGHT, WIDTH, 3), 210, dtype=np.uint8)
        if self.present:
            cv2.circle(frame, (int(self.ball_uv[0]), int(self.ball_uv[1])),
                       self.radius, (0, 0, 255), -1)
        return frame, self._t


class ScriptedVerifier(VerifierInterface):
    """Vérificateur dont les réponses sont imposées par le test."""

    def __init__(self, grasp=VerificationStatus.VERIFIED, place=VerificationStatus.VERIFIED):
        self.grasp = grasp
        self.place = place
        self.grasp_calls = 0
        self.place_calls = 0

    def verify_grasp(self, source_uv_px):
        self.grasp_calls += 1
        return VerificationOutcome(self.grasp, "scripté")

    def verify_place(self):
        self.place_calls += 1
        return VerificationOutcome(self.place, "scripté")


def make_homography():
    """Homographie simple: l'image 640x480 couvre x in [0.12,0.30], y in [-0.12,0.12]."""
    pixels = [[0, 0], [WIDTH, 0], [0, HEIGHT], [WIDTH, HEIGHT]]
    table = [[0.12, -0.12], [0.12, 0.12], [0.30, -0.12], [0.30, 0.12]]
    return fit_homography(pixels, table).H


def make_workspace(**overrides):
    params = dict(
        x_min_m=0.12, x_max_m=0.30, y_min_m=-0.12, y_max_m=0.12,
        z_min_m=0.01, z_max_m=0.25,
        z_safe_m=0.12, z_grasp_m=0.03, z_release_m=0.045,
        max_speed_scale=0.2, max_accel_scale=0.2, max_descent_m=0.12, max_retries=2,
        home_pose=Pose6D(0.15, 0.0, 0.20, 3.14159, 0.0, 0.0),
        safe_pose=Pose6D(0.15, -0.10, 0.20, 3.14159, 0.0, 0.0),
    )
    params.update(overrides)
    ws = Workspace(**params)
    ws.validate()
    return ws


def make_pp_config(**overrides):
    cfg = {
        "grasp_orientation": {"roll_rad": 3.14159, "pitch_rad": 0.0, "yaw_rad": 0.0},
        "release_orientation": {"roll_rad": 3.14159, "pitch_rad": 0.0, "yaw_rad": 0.0},
        "target_square": {"source": "static", "x_m": 0.20, "y_m": -0.08},
        "timing": {"grasp_settle_s": 0.0, "release_settle_s": 0.0, "pre_detect_settle_s": 0.0},
        "detection": {"timeout_s": 2.0},
    }
    cfg.update(overrides)
    return PickPlaceConfig(cfg)


def make_machine(camera=None, robot=None, verifier=None, workspace=None,
                 dry_run=False, target_provider=None, **pp_overrides):
    detector = BallDetector(DetectorConfig(
        hsv_ranges=[HsvRange.from_list([0, 10, 120, 255, 80, 255]),
                    HsvRange.from_list([170, 179, 120, 255, 80, 255])],
        min_area_px=100.0, min_circularity=0.7,
    ))
    ws = workspace or make_workspace()
    return PickPlaceStateMachine(
        camera=camera or FakeCamera(),
        detector=detector,
        stabilizer=TemporalStabilizer(window=5, min_valid=4, max_std_px=2.0),
        homography=make_homography(),
        workspace=ws,
        robot=robot or MockRobot(home_pose=ws.home_pose),
        verifier=verifier,
        config=make_pp_config(**pp_overrides),
        dry_run=dry_run,
        target_provider=target_provider,
    )


class TestHappyPath:
    def test_full_cycle_succeeds(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        verifier = ScriptedVerifier()
        result = make_machine(robot=robot, verifier=verifier).run_cycle()

        assert result.success
        assert result.reason is FailureReason.NONE
        assert result.grasp_check is VerificationStatus.VERIFIED
        assert result.place_check is VerificationStatus.VERIFIED
        assert verifier.grasp_calls == 1
        assert verifier.place_calls == 1

    def test_sequence_order_is_respected(self):
        """La séquence exacte compte: ouvrir, approcher, descendre, fermer..."""
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        make_machine(robot=robot, verifier=ScriptedVerifier()).run_cycle()

        actions = [h.split("(")[0].split()[0] for h in robot.history]
        assert actions[1] == "open_gripper"          # 1. pince ouverte d'abord
        i_close = actions.index("close_gripper")
        i_first_move = actions.index("move_to_pose")
        i_descend = next(i for i, a in enumerate(actions) if a == "move_cartesian_vertical")
        assert i_first_move < i_descend < i_close     # approche, descente, prise

    def test_all_xy_moves_happen_at_z_safe(self):
        """Garde-fou majeur: aucun déplacement XY à une autre hauteur."""
        ws = make_workspace()
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        make_machine(robot=robot, workspace=ws, verifier=ScriptedVerifier()).run_cycle()

        for line in robot.history:
            if line.startswith("move_to_pose"):
                z = float(line.split("z=")[1].split(" ")[0])
                # Les seules exceptions autorisées sont les poses safe/home.
                assert z in (pytest.approx(ws.z_safe_m), pytest.approx(ws.safe_pose.z_m))

    def test_ball_position_is_converted_to_meters(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        camera = FakeCamera(ball_uv=(WIDTH // 2, HEIGHT // 2))
        result = make_machine(camera=camera, robot=robot, verifier=ScriptedVerifier()).run_cycle()
        assert result.ball_xy is not None
        # Centre image -> centre de la zone calibrée.
        assert result.ball_xy.x_m == pytest.approx(0.21, abs=0.01)
        assert result.ball_xy.y_m == pytest.approx(0.00, abs=0.01)


class TestFailurePaths:
    def test_no_ball_reports_no_ball_detected(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        result = make_machine(camera=FakeCamera(present=False), robot=robot).run_cycle()
        assert not result.success
        assert result.reason is FailureReason.NO_BALL_DETECTED
        # Aucun mouvement du bras n'a été tenté.
        assert not any(h.startswith("move_") for h in robot.history)

    def test_target_out_of_workspace_stops_before_moving(self):
        """Une zone trop étroite rend la balle inatteignable: aucun mouvement."""
        ws = make_workspace(x_min_m=0.12, x_max_m=0.14)
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        result = make_machine(robot=robot, workspace=ws).run_cycle()

        assert not result.success
        assert result.reason is FailureReason.TARGET_OUT_OF_WORKSPACE
        assert not any(h.startswith("move_to_pose") for h in robot.history)

    def test_failed_grasp_does_not_go_to_target(self):
        """Prise ratée: on ne transporte rien, on repasse en pose sûre."""
        ws = make_workspace()
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        verifier = ScriptedVerifier(grasp=VerificationStatus.FAILED)
        result = make_machine(robot=robot, workspace=ws, verifier=verifier).run_cycle()

        assert not result.success
        assert result.reason is FailureReason.GRASP_NOT_VERIFIED
        assert verifier.place_calls == 0  # jamais de dépôt après une prise ratée

        # La cible n'a pas été approchée.
        target_moves = [h for h in robot.history if "x=+0.2000" in h and "y=-0.0800" in h]
        assert not target_moves

    def test_uncertain_grasp_is_refused_by_default(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        verifier = ScriptedVerifier(grasp=VerificationStatus.UNCERTAIN)
        result = make_machine(robot=robot, verifier=verifier).run_cycle()
        assert not result.success
        assert result.reason is FailureReason.GRASP_NOT_VERIFIED
        assert verifier.place_calls == 0

    def test_uncertain_grasp_accepted_when_configured(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        verifier = ScriptedVerifier(grasp=VerificationStatus.UNCERTAIN)
        result = make_machine(
            robot=robot, verifier=verifier, accept_uncertain_grasp=True
        ).run_cycle()
        assert result.success
        assert verifier.place_calls == 1

    def test_failed_place_is_reported(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        verifier = ScriptedVerifier(place=VerificationStatus.FAILED)
        result = make_machine(robot=robot, verifier=verifier).run_cycle()
        assert not result.success
        assert result.reason is FailureReason.PLACE_NOT_VERIFIED
        assert result.grasp_check is VerificationStatus.VERIFIED

    def test_motion_failure_triggers_recovery(self):
        ws = make_workspace()
        robot = MockRobot(home_pose=ws.home_pose, fail_on=["move_to_pose"])
        robot.connect()
        result = make_machine(robot=robot, workspace=ws, verifier=ScriptedVerifier()).run_cycle()
        assert not result.success
        assert result.reason is FailureReason.MOTION_FAILED

    def test_gripper_failure_aborts(self):
        robot = MockRobot(home_pose=make_workspace().home_pose, fail_on=["open_gripper"])
        robot.connect()
        result = make_machine(robot=robot).run_cycle()
        assert not result.success
        assert result.reason is FailureReason.MOTION_FAILED


class TestDryRun:
    def test_dry_run_sends_no_command(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        machine = make_machine(robot=robot, dry_run=True)
        result = machine.run_cycle()

        assert result.success
        # connect() est la seule entrée de l'historique.
        assert [h for h in robot.history if h.startswith(("move_", "open_", "close_"))] == []

    def test_dry_run_still_enforces_workspace(self):
        """Le dry-run valide la logique, y compris les refus de sécurité."""
        ws = make_workspace(x_min_m=0.12, x_max_m=0.14)
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        result = make_machine(robot=robot, workspace=ws, dry_run=True).run_cycle()
        assert result.reason is FailureReason.TARGET_OUT_OF_WORKSPACE


class TestRetries:
    def test_retries_are_bounded(self):
        """Jamais de retry infini: on s'arrête à max_retries + 1 tentatives."""
        ws = make_workspace(max_retries=2)
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        machine = make_machine(camera=FakeCamera(present=False), robot=robot, workspace=ws)
        results = machine.run(max_cycles=10)

        assert len(results) == 3          # 1 tentative + 2 retries
        assert machine.state is State.ABORTED

    def test_zero_retries_stops_immediately(self):
        ws = make_workspace(max_retries=0)
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        machine = make_machine(camera=FakeCamera(present=False), robot=robot, workspace=ws)
        assert len(machine.run(max_cycles=5)) == 1

    def test_invalid_max_cycles_rejected(self):
        with pytest.raises(ValueError, match="max_cycles"):
            make_machine().run(max_cycles=0)


class TestDynamicTarget:
    def test_target_provider_overrides_static_square(self):
        """Point d'extension ArUco/AprilTag: la V2 ne touchera pas au cycle."""
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        machine = make_machine(
            robot=robot, verifier=ScriptedVerifier(),
            target_provider=lambda: TablePoint(0.25, 0.10),
        )
        assert machine.run_cycle().success
        assert any("x=+0.2500" in h and "y=+0.1000" in h for h in robot.history)

    def test_unreachable_dynamic_target_is_refused(self):
        robot = MockRobot(home_pose=make_workspace().home_pose)
        robot.connect()
        machine = make_machine(robot=robot, target_provider=lambda: TablePoint(0.90, 0.0))
        result = machine.run_cycle()
        assert result.reason is FailureReason.TARGET_OUT_OF_WORKSPACE


class TestRecovery:
    def test_recover_stops_when_lift_impossible(self):
        """Si la remontée échoue, on STOPPE au lieu de traîner sur la table."""
        ws = make_workspace()
        robot = MockRobot(home_pose=ws.home_pose, fail_on=["move_cartesian_vertical"])
        robot.connect()
        machine = make_machine(robot=robot, workspace=ws)
        assert machine.recover_to_safe() is False
        assert "stop()" in robot.history

    def test_recover_reaches_safe_pose(self):
        ws = make_workspace()
        robot = MockRobot(home_pose=ws.home_pose)
        robot.connect()
        machine = make_machine(robot=robot, workspace=ws)
        assert machine.recover_to_safe() is True
        assert robot.get_current_pose() == ws.safe_pose
