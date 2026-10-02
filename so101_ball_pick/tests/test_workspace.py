"""Tests des garde-fous de sécurité. Un test qui casse ici = risque matériel."""

import pytest

from so101_ball_pick.types import Pose6D, TablePoint
from so101_ball_pick.workspace import Workspace, WorkspaceViolation, point_in_polygon


def make_workspace(**overrides) -> Workspace:
    params = dict(
        x_min_m=0.12, x_max_m=0.30,
        y_min_m=-0.12, y_max_m=0.12,
        z_min_m=0.01, z_max_m=0.25,
        z_safe_m=0.12, z_grasp_m=0.03, z_release_m=0.045,
        max_speed_scale=0.2, max_accel_scale=0.2,
        max_descent_m=0.12, max_retries=2,
        home_pose=Pose6D(0.15, 0.0, 0.20, 3.14159, 0.0, 0.0),
        safe_pose=Pose6D(0.15, -0.10, 0.20, 3.14159, 0.0, 0.0),
    )
    params.update(overrides)
    ws = Workspace(**params)
    ws.validate()
    return ws


class TestValidation:
    def test_valid_config_passes(self):
        make_workspace()

    def test_inverted_xy_limits_rejected(self):
        with pytest.raises(WorkspaceViolation, match="XY"):
            make_workspace(x_min_m=0.30, x_max_m=0.12)

    def test_z_safe_below_z_grasp_rejected(self):
        with pytest.raises(WorkspaceViolation, match="z_safe_m"):
            make_workspace(z_safe_m=0.02, z_grasp_m=0.05)

    def test_z_grasp_outside_bounds_rejected(self):
        with pytest.raises(WorkspaceViolation, match="z_grasp_m"):
            make_workspace(z_grasp_m=0.001)

    def test_descent_longer_than_max_rejected(self):
        """Config piège: z_safe très haut et max_descent petit."""
        with pytest.raises(WorkspaceViolation, match="max_descent_m"):
            make_workspace(z_safe_m=0.20, z_grasp_m=0.02, max_descent_m=0.05)

    def test_speed_scale_above_one_rejected(self):
        with pytest.raises(WorkspaceViolation, match="max_speed_scale"):
            make_workspace(max_speed_scale=1.5)

    def test_negative_retries_rejected(self):
        with pytest.raises(WorkspaceViolation, match="max_retries"):
            make_workspace(max_retries=-1)

    def test_degenerate_polygon_rejected(self):
        with pytest.raises(WorkspaceViolation, match="polygon_m"):
            make_workspace(polygon_m=[[0.0, 0.0], [1.0, 1.0]])


class TestPointChecks:
    def test_center_is_inside(self):
        ws = make_workspace()
        assert ws.check_point(TablePoint(0.20, 0.0)).ok

    def test_x_too_far_is_out(self):
        ws = make_workspace()
        check = ws.check_point(TablePoint(0.50, 0.0))
        assert not check.ok
        assert check.code == "TARGET_OUT_OF_WORKSPACE"

    def test_y_too_far_is_out(self):
        ws = make_workspace()
        check = ws.check_point(TablePoint(0.20, 0.30))
        assert not check.ok
        assert check.code == "TARGET_OUT_OF_WORKSPACE"

    def test_boundary_is_inclusive(self):
        ws = make_workspace()
        assert ws.check_point(TablePoint(0.12, -0.12)).ok
        assert ws.check_point(TablePoint(0.30, 0.12)).ok

    def test_negative_x_is_out(self):
        """Un signe inversé dans la calibration doit être attrapé ici."""
        ws = make_workspace()
        assert not ws.check_point(TablePoint(-0.20, 0.0)).ok

    def test_meters_vs_millimeters_confusion_is_caught(self):
        """0.20 m saisi par erreur comme 200 (mm) doit sortir du workspace."""
        ws = make_workspace()
        assert not ws.check_point(TablePoint(200.0, 0.0)).ok


class TestPolygon:
    def test_point_in_polygon_square(self):
        square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        assert point_in_polygon(0.5, 0.5, square)
        assert not point_in_polygon(1.5, 0.5, square)
        assert not point_in_polygon(0.5, -0.5, square)

    def test_point_in_polygon_l_shape(self):
        """Un polygone concave doit exclure le creux."""
        l_shape = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]
        assert point_in_polygon(0.5, 1.5, l_shape)
        assert not point_in_polygon(1.5, 1.5, l_shape)

    def test_polygon_narrows_the_box(self):
        ws = make_workspace(polygon_m=[[0.15, -0.05], [0.25, -0.05], [0.25, 0.05], [0.15, 0.05]])
        assert ws.check_point(TablePoint(0.20, 0.0)).ok
        # Dans la boîte, mais hors du polygone.
        assert not ws.check_point(TablePoint(0.13, 0.11)).ok


class TestPoseAndDescent:
    def test_pose_at_z_safe_ok(self):
        ws = make_workspace()
        assert ws.check_pose(Pose6D(0.20, 0.0, ws.z_safe_m, 3.14, 0.0, 0.0)).ok

    def test_pose_below_z_min_rejected(self):
        ws = make_workspace()
        check = ws.check_pose(Pose6D(0.20, 0.0, -0.05, 3.14, 0.0, 0.0))
        assert not check.ok
        assert check.code == "Z_OUT_OF_LIMITS"

    def test_valid_descent_accepted(self):
        ws = make_workspace()
        assert ws.check_descent(ws.z_safe_m, ws.z_grasp_m).ok

    def test_upward_move_is_not_a_descent(self):
        ws = make_workspace()
        check = ws.check_descent(0.03, 0.12)
        assert not check.ok
        assert check.code == "NOT_A_DESCENT"

    def test_descent_below_z_min_rejected(self):
        """Le cas dangereux: écraser la pince sur la table."""
        ws = make_workspace()
        check = ws.check_descent(ws.z_safe_m, -0.02)
        assert not check.ok
        assert check.code == "Z_OUT_OF_LIMITS"

    def test_too_long_descent_rejected(self):
        # Config valide (z_safe->z_grasp = 90 mm < 120 mm), mais une descente
        # demandée depuis plus haut que z_safe dépasse le plafond.
        ws = make_workspace()
        check = ws.check_descent(0.20, 0.02)
        assert not check.ok
        assert check.code == "DESCENT_TOO_LONG"


class TestSpeedClamp:
    def test_excessive_speed_is_clamped(self):
        ws = make_workspace(max_speed_scale=0.2)
        assert ws.clamp_speed(0.9) == pytest.approx(0.2)

    def test_reasonable_speed_untouched(self):
        ws = make_workspace(max_speed_scale=0.2)
        assert ws.clamp_speed(0.1) == pytest.approx(0.1)

    def test_zero_speed_becomes_minimum(self):
        ws = make_workspace()
        assert ws.clamp_speed(0.0) > 0.0


class TestFromConfig:
    def test_builds_from_yaml_like_dict(self):
        cfg = {
            "base_frame": "base_link",
            "limits": {"x_min_m": 0.1, "x_max_m": 0.3, "y_min_m": -0.1,
                       "y_max_m": 0.1, "z_min_m": 0.01, "z_max_m": 0.25},
            "heights": {"z_safe_m": 0.12, "z_grasp_m": 0.03, "z_release_m": 0.05},
            "motion": {"max_speed_scale": 0.2, "max_accel_scale": 0.2,
                       "max_descent_m": 0.12, "max_retries": 2},
            "poses": {
                "home": {"x_m": 0.15, "y_m": 0.0, "z_m": 0.2,
                         "roll_rad": 3.14, "pitch_rad": 0.0, "yaw_rad": 0.0},
                "safe": {"x_m": 0.15, "y_m": -0.1, "z_m": 0.2,
                         "roll_rad": 3.14, "pitch_rad": 0.0, "yaw_rad": 0.0},
            },
        }
        ws = Workspace.from_config(cfg, {"base_frame": "base_link"})
        assert ws.base_frame == "base_link"
        assert ws.home_pose is not None
        assert ws.check_point(TablePoint(0.2, 0.0)).ok
