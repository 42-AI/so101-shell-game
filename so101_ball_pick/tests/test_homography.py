"""Tests de l'homographie: exactitude, unités, refus des cas dégénérés."""

import os
import tempfile

import numpy as np
import pytest

from so101_ball_pick.homography import (
    CalibrationError,
    check_not_collinear,
    evaluate_homography,
    fit_homography,
    load_calibration_points,
    load_homography,
    pixel_to_table,
    pixels_to_table_batch,
    save_homography,
    table_to_pixel,
)


def make_synthetic_correspondences(noise_m=0.0, seed=0):
    """Grille 4x4 avec une homographie connue (échelle + perspective légère)."""
    rng = np.random.default_rng(seed)
    H_true = np.array([
        [2.0e-4, 0.0,    0.10],
        [0.0,    2.0e-4, -0.15],
        [1.0e-6, 5.0e-7, 1.0],
    ])
    us, vs = np.meshgrid(np.linspace(200, 1000, 4), np.linspace(150, 600, 4))
    pixels = np.stack([us.ravel(), vs.ravel()], axis=1)
    table = pixels_to_table_batch(H_true, pixels)
    if noise_m > 0:
        table = table + rng.normal(0.0, noise_m, table.shape)
    return pixels, table, H_true


class TestFit:
    def test_exact_fit_has_negligible_error(self):
        pixels, table, _ = make_synthetic_correspondences()
        fit = fit_homography(pixels, table)
        # Données parfaites: erreur au niveau du bruit numérique de RANSAC,
        # soit ~1e-9 m — 6 ordres de grandeur sous le micron.
        assert fit.report.rms_err_m < 1e-7
        assert fit.report.max_err_m < 1e-7
        assert fit.report.n_inliers == len(pixels)

    def test_recovers_known_mapping(self):
        pixels, table, H_true = make_synthetic_correspondences()
        fit = fit_homography(pixels, table)
        for u, v in [(300.0, 200.0), (750.0, 480.0)]:
            expected = pixel_to_table(H_true, u, v)
            actual = pixel_to_table(fit.H, u, v)
            assert actual.x_m == pytest.approx(expected.x_m, abs=1e-7)
            assert actual.y_m == pytest.approx(expected.y_m, abs=1e-7)

    def test_noisy_fit_reports_millimetric_error(self):
        pixels, table, _ = make_synthetic_correspondences(noise_m=0.001, seed=42)
        fit = fit_homography(pixels, table, ransac_reproj_threshold_m=0.005)
        # Bruit de 1 mm -> RMS du même ordre, jamais des mètres ni des microns.
        assert 1e-4 < fit.report.rms_err_m < 5e-3

    def test_report_metrics_are_ordered(self):
        pixels, table, _ = make_synthetic_correspondences(noise_m=0.002, seed=7)
        report = fit_homography(pixels, table, ransac_reproj_threshold_m=0.01).report
        assert report.median_err_m <= report.max_err_m
        assert report.mean_err_m <= report.max_err_m
        assert report.rms_err_m >= report.mean_err_m  # inégalité de Jensen

    def test_mm_conversion_is_exactly_1000x(self):
        pixels, table, _ = make_synthetic_correspondences(noise_m=0.001, seed=3)
        report = fit_homography(pixels, table, ransac_reproj_threshold_m=0.01).report
        d = report.as_dict()
        assert d["rms_err_mm"] == pytest.approx(d["rms_err_m"] * 1000.0)
        assert d["max_err_mm"] == pytest.approx(d["max_err_m"] * 1000.0)


class TestRejections:
    def test_too_few_points(self):
        with pytest.raises(CalibrationError, match="Au moins 4"):
            fit_homography([[0, 0], [1, 0], [0, 1]], [[0, 0], [1, 0], [0, 1]])

    def test_mismatched_counts(self):
        with pytest.raises(CalibrationError, match="incohérent"):
            fit_homography([[0, 0], [1, 0], [0, 1], [1, 1]], [[0, 0], [1, 0], [0, 1]])

    def test_collinear_points_rejected(self):
        pixels = [[float(i) * 100, float(i) * 100] for i in range(6)]
        table = [[float(i) * 0.01, float(i) * 0.01] for i in range(6)]
        with pytest.raises(CalibrationError, match="colinéaires"):
            fit_homography(pixels, table)

    def test_check_not_collinear_accepts_grid(self):
        grid = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        check_not_collinear(grid)  # ne doit rien lever


class TestRoundTrip:
    def test_pixel_to_table_and_back(self):
        pixels, table, _ = make_synthetic_correspondences()
        H = fit_homography(pixels, table).H
        u0, v0 = 512.0, 384.0
        point = pixel_to_table(H, u0, v0)
        u1, v1 = table_to_pixel(H, point.x_m, point.y_m)
        assert u1 == pytest.approx(u0, abs=1e-6)
        assert v1 == pytest.approx(v0, abs=1e-6)

    def test_batch_matches_single(self):
        pixels, table, _ = make_synthetic_correspondences()
        H = fit_homography(pixels, table).H
        batch = pixels_to_table_batch(H, pixels)
        for i, (u, v) in enumerate(pixels):
            single = pixel_to_table(H, u, v)
            assert single.x_m == pytest.approx(batch[i, 0])
            assert single.y_m == pytest.approx(batch[i, 1])


class TestPersistence:
    def test_save_then_load(self):
        pixels, table, _ = make_synthetic_correspondences()
        fit = fit_homography(pixels, table)
        with tempfile.TemporaryDirectory() as d:
            npy, yml = os.path.join(d, "h.npy"), os.path.join(d, "h.yaml")
            save_homography(fit.H, npy, yml, fit.report)
            loaded = load_homography(npy, yml)
            assert np.allclose(loaded, fit.H)

    def test_missing_file_is_refused(self):
        with pytest.raises(CalibrationError, match="Calibration absente"):
            load_homography("/nonexistent/h.npy")

    def test_degenerate_matrix_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            npy = os.path.join(d, "h.npy")
            np.save(npy, np.zeros((3, 3)))
            with pytest.raises(CalibrationError, match="déterminant"):
                load_homography(npy)

    def test_wrong_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            npy = os.path.join(d, "h.npy")
            np.save(npy, np.eye(4))
            with pytest.raises(CalibrationError, match="shape"):
                load_homography(npy)

    def test_inaccurate_calibration_is_refused(self):
        """Le garde-fou de production: RMS trop grand -> refus au chargement."""
        pixels, table, _ = make_synthetic_correspondences(noise_m=0.02, seed=11)
        fit = fit_homography(pixels, table, ransac_reproj_threshold_m=0.1)
        with tempfile.TemporaryDirectory() as d:
            npy, yml = os.path.join(d, "h.npy"), os.path.join(d, "h.yaml")
            save_homography(fit.H, npy, yml, fit.report)
            with pytest.raises(CalibrationError, match="CALIBRATION_INACCURATE"):
                load_homography(npy, yml, max_rms_err_m=0.005)


class TestPointsFile:
    def _write(self, tmpdir, content):
        path = os.path.join(tmpdir, "points.yaml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def test_loads_valid_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, """
units: {pixel: px, table: m}
base_frame: base_link
points:
  - {label: A, u_px: 100, v_px: 100, x_m: 0.10, y_m: -0.10}
  - {label: B, u_px: 500, v_px: 100, x_m: 0.10, y_m:  0.10}
  - {label: C, u_px: 100, v_px: 400, x_m: 0.30, y_m: -0.10}
  - {label: D, u_px: 500, v_px: 400, x_m: 0.30, y_m:  0.10}
""")
            pixels, table, meta = load_calibration_points(path)
            assert pixels.shape == (4, 2)
            assert table.shape == (4, 2)
            assert meta["labels"] == ["A", "B", "C", "D"]
            assert meta["base_frame"] == "base_link"

    def test_millimeter_units_are_refused(self):
        """Le mélange mm/m est la première cause d'erreur d'un facteur 1000."""
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, """
units: {pixel: px, table: mm}
points:
  - {u_px: 1, v_px: 1, x_m: 1, y_m: 1}
  - {u_px: 2, v_px: 1, x_m: 2, y_m: 1}
  - {u_px: 1, v_px: 2, x_m: 1, y_m: 2}
  - {u_px: 2, v_px: 2, x_m: 2, y_m: 2}
""")
            with pytest.raises(CalibrationError, match="mètres"):
                load_calibration_points(path)

    def test_too_few_points_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, """
units: {table: m}
points:
  - {u_px: 1, v_px: 1, x_m: 0.1, y_m: 0.1}
""")
            with pytest.raises(CalibrationError, match="Au moins 4"):
                load_calibration_points(path)


class TestEvaluate:
    def test_identity_has_zero_error(self):
        pixels = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        report = evaluate_homography(np.eye(3), pixels, pixels)
        assert report.max_err_m == pytest.approx(0.0)
        assert report.n_points == 4
