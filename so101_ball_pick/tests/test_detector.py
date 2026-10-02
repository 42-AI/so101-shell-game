"""Tests du détecteur sur images synthétiques (aucune caméra requise)."""

import cv2
import numpy as np
import pytest

from so101_ball_pick.ball_detector import (
    BallDetector,
    DetectorConfig,
    HsvRange,
    TemporalStabilizer,
    circularity,
)
from so101_ball_pick.types import BallDetection

RED_LOW = HsvRange.from_list([0, 10, 120, 255, 80, 255])
RED_HIGH = HsvRange.from_list([170, 179, 120, 255, 80, 255])
GREEN = HsvRange.from_list([40, 85, 80, 255, 60, 255])


def make_config(**overrides) -> DetectorConfig:
    params = dict(
        hsv_ranges=[RED_LOW, RED_HIGH],
        min_area_px=100.0, max_area_px=60000.0,
        min_radius_px=5.0, max_radius_px=150.0,
        min_circularity=0.7, border_margin_px=5,
    )
    params.update(overrides)
    return DetectorConfig(**params)


def scene(width=640, height=480, bg=(200, 200, 200)):
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = bg
    return img


def draw_ball(img, center, radius, color_bgr=(0, 0, 255)):
    cv2.circle(img, center, radius, color_bgr, -1)
    return img


class TestCircularity:
    def test_perfect_disk_near_one(self):
        img = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(img, (100, 100), 50, 255, -1)
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = contours[0]
        value = circularity(cv2.contourArea(c), cv2.arcLength(c, True))
        # Un disque rastérisé a un périmètre légèrement surestimé: ~0.89.
        assert 0.85 < value <= 1.05

    def test_square_is_around_pi_over_four(self):
        img = np.zeros((200, 200), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (150, 150), 255, -1)
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = contours[0]
        value = circularity(cv2.contourArea(c), cv2.arcLength(c, True))
        assert value == pytest.approx(np.pi / 4, abs=0.08)

    def test_zero_perimeter_is_safe(self):
        assert circularity(100.0, 0.0) == 0.0


class TestDetection:
    def test_finds_red_ball(self):
        det = BallDetector(make_config()).detect(draw_ball(scene(), (320, 240), 30))
        assert det.found
        assert det.u_px == pytest.approx(320, abs=2)
        assert det.v_px == pytest.approx(240, abs=2)
        assert det.radius_px == pytest.approx(30, abs=3)
        assert det.circularity > 0.85

    def test_no_ball_returns_not_found(self):
        det = BallDetector(make_config()).detect(scene())
        assert not det.found
        assert det.reason in ("NO_CONTOUR", "ALL_CANDIDATES_REJECTED")
        assert det.debug_mask is not None

    def test_empty_frame_does_not_raise(self):
        det = BallDetector(make_config()).detect(np.zeros((0, 0, 3), dtype=np.uint8))
        assert not det.found
        assert det.reason == "EMPTY_FRAME"

    def test_wrong_color_is_ignored(self):
        """Une balle verte ne doit pas être vue par un détecteur rouge."""
        img = draw_ball(scene(), (320, 240), 30, color_bgr=(0, 255, 0))
        assert not BallDetector(make_config()).detect(img).found

    def test_green_config_finds_green_ball(self):
        img = draw_ball(scene(), (320, 240), 30, color_bgr=(0, 255, 0))
        assert BallDetector(make_config(hsv_ranges=[GREEN])).detect(img).found

    def test_timestamp_is_propagated(self):
        det = BallDetector(make_config()).detect(draw_ball(scene(), (320, 240), 30), timestamp=123.5)
        assert det.timestamp == pytest.approx(123.5)


class TestRedWrapAround:
    """Le rouge est à cheval sur H=0/H=179: il faut les deux intervalles."""

    def test_single_low_range_misses_high_hue_red(self):
        # Rouge dont la teinte tombe côté H≈176 en convention OpenCV.
        img = scene()
        hsv = np.full((480, 640, 3), (0, 0, 200), dtype=np.uint8)
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        cv2.circle(hsv_img, (320, 240), 30, (176, 220, 220), -1)
        img = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)

        only_low = BallDetector(make_config(hsv_ranges=[RED_LOW]))
        both = BallDetector(make_config(hsv_ranges=[RED_LOW, RED_HIGH]))
        assert not only_low.detect(img).found
        assert both.detect(img).found


class TestFilters:
    def test_too_small_is_rejected(self):
        img = draw_ball(scene(), (320, 240), 3)
        assert not BallDetector(make_config(min_area_px=500.0)).detect(img).found

    def test_too_large_is_rejected(self):
        img = draw_ball(scene(), (320, 240), 100)
        assert not BallDetector(make_config(max_area_px=1000.0)).detect(img).found

    def test_radius_filter(self):
        img = draw_ball(scene(), (320, 240), 30)
        assert not BallDetector(make_config(min_radius_px=50.0)).detect(img).found
        assert not BallDetector(make_config(max_radius_px=10.0)).detect(img).found

    def test_non_circular_blob_rejected(self):
        img = scene()
        cv2.rectangle(img, (200, 100), (450, 140), (0, 0, 255), -1)  # bande allongée
        assert not BallDetector(make_config(min_circularity=0.8)).detect(img).found

    def test_ball_at_border_rejected(self):
        img = draw_ball(scene(), (2, 240), 30)
        assert not BallDetector(make_config(border_margin_px=20)).detect(img).found

    def test_roi_excludes_outside_ball(self):
        img = draw_ball(scene(), (100, 100), 30)
        cfg = make_config(roi=(300, 200, 200, 200))
        assert not BallDetector(cfg).detect(img).found

    def test_roi_keeps_inside_ball(self):
        img = draw_ball(scene(), (400, 300), 30)
        cfg = make_config(roi=(300, 200, 200, 200))
        assert BallDetector(cfg).detect(img).found


class TestBestCandidate:
    def test_picks_the_round_one_not_the_first(self):
        """Deux blobs rouges: le carré est en premier dans l'image, la balle
        doit quand même gagner grâce au score de circularité."""
        img = scene()
        cv2.rectangle(img, (60, 60), (160, 160), (0, 0, 255), -1)
        draw_ball(img, (450, 350), 35)
        det = BallDetector(make_config(min_circularity=0.85)).detect(img)
        assert det.found
        assert det.u_px == pytest.approx(450, abs=3)
        assert det.v_px == pytest.approx(350, abs=3)

    def test_two_balls_one_is_chosen(self):
        img = scene()
        draw_ball(img, (150, 150), 20)
        draw_ball(img, (480, 330), 45)
        det = BallDetector(make_config()).detect(img)
        assert det.found
        # Score départagé par l'aire à circularité égale: la grosse gagne.
        assert det.u_px == pytest.approx(480, abs=5)


class TestMorphology:
    def test_closing_fills_speckled_ball(self):
        """Une balle trouée par du bruit reste détectée après fermeture."""
        rng = np.random.default_rng(0)
        img = draw_ball(scene(), (320, 240), 40)
        for _ in range(150):
            x = int(rng.integers(285, 355))
            y = int(rng.integers(205, 275))
            cv2.circle(img, (x, y), 2, (200, 200, 200), -1)
        cfg = make_config(close_ksize=11, close_iterations=3, min_circularity=0.75)
        assert BallDetector(cfg).detect(img).found

    def test_opening_removes_salt_noise(self):
        rng = np.random.default_rng(1)
        img = scene()
        for _ in range(300):
            x, y = int(rng.integers(0, 640)), int(rng.integers(0, 480))
            cv2.circle(img, (x, y), 1, (0, 0, 255), -1)
        cfg = make_config(open_ksize=7, open_iterations=2)
        assert not BallDetector(cfg).detect(img).found


class TestStabilizer:
    def _det(self, u, v, found=True):
        return BallDetection(found=found, u_px=u, v_px=v, radius_px=20.0,
                             area_px=1200.0, circularity=0.9, timestamp=0.0)

    def test_stable_sequence_accepted(self):
        s = TemporalStabilizer(window=5, min_valid=4, max_std_px=3.0)
        for i in range(5):
            s.push(self._det(320.0 + i * 0.2, 240.0 - i * 0.2))
        r = s.result()
        assert r.ok
        assert r.u_px == pytest.approx(320.4, abs=0.5)
        assert r.n_samples == 5

    def test_jittery_sequence_rejected(self):
        s = TemporalStabilizer(window=5, min_valid=4, max_std_px=2.0)
        for u in (300.0, 340.0, 305.0, 350.0, 310.0):
            s.push(self._det(u, 240.0))
        r = s.result()
        assert not r.ok
        assert "UNSTABLE" in r.reason

    def test_too_few_detections_rejected(self):
        s = TemporalStabilizer(window=5, min_valid=4, max_std_px=3.0)
        s.push(self._det(320.0, 240.0))
        s.push(self._det(0, 0, found=False))
        s.push(self._det(0, 0, found=False))
        r = s.result()
        assert not r.ok
        assert "NOT_ENOUGH_DETECTIONS" in r.reason

    def test_median_is_robust_to_one_outlier(self):
        s = TemporalStabilizer(window=7, min_valid=5, max_std_px=100.0, use_median=True)
        for _ in range(6):
            s.push(self._det(320.0, 240.0))
        s.push(self._det(600.0, 240.0))  # aberration isolée
        assert s.result().u_px == pytest.approx(320.0, abs=1.0)

    def test_window_slides(self):
        s = TemporalStabilizer(window=3, min_valid=3, max_std_px=1.0)
        for u in (100.0, 100.0, 100.0, 500.0, 500.0, 500.0):
            s.push(self._det(u, 240.0))
        assert s.result().u_px == pytest.approx(500.0)

    def test_reset_clears_buffer(self):
        s = TemporalStabilizer(window=3, min_valid=3, max_std_px=1.0)
        for _ in range(3):
            s.push(self._det(100.0, 100.0))
        assert s.result().ok
        s.reset()
        assert not s.result().ok

    def test_min_valid_above_window_rejected(self):
        with pytest.raises(ValueError, match="min_valid"):
            TemporalStabilizer(window=3, min_valid=5)


class TestConfigParsing:
    def test_from_config_dict(self):
        cfg = DetectorConfig.from_config({
            "hsv_ranges": [[0, 10, 120, 255, 80, 255], [170, 179, 120, 255, 80, 255]],
            "min_area_px": 200.0, "min_circularity": 0.72,
        })
        assert len(cfg.hsv_ranges) == 2
        assert cfg.min_area_px == 200.0

    def test_bad_range_length_rejected(self):
        with pytest.raises(ValueError, match="Intervalle HSV"):
            HsvRange.from_list([0, 10, 120])

    def test_empty_ranges_rejected(self):
        with pytest.raises(ValueError, match="hsv_ranges"):
            DetectorConfig.from_config({"hsv_ranges": []})


class TestDebugRendering:
    def test_draw_debug_returns_same_shape(self):
        detector = BallDetector(make_config())
        img = draw_ball(scene(), (320, 240), 30)
        det = detector.detect(img)
        canvas = detector.draw_debug(img, det)
        assert canvas.shape == img.shape
        assert not np.array_equal(canvas, img)  # quelque chose a été dessiné

    def test_draw_debug_handles_not_found(self):
        detector = BallDetector(make_config())
        img = scene()
        canvas = detector.draw_debug(img, detector.detect(img))
        assert canvas.shape == img.shape
