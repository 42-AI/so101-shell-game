"""Homographie plan image -> plan table, exprimée dans le frame de base robot.

Hypothèse: la table est plane et la caméra est fixe. Sous ces conditions, la
transformation (u,v) px -> (x,y) m est exactement une homographie 3x3, sans
avoir besoin des intrinsèques ni d'une calibration extrinsèque complète.

Règle d'unité: l'entrée est en PIXELS, la sortie est en MÈTRES. Les
millimètres n'apparaissent que dans l'affichage des rapports d'erreur.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from .logger import get_logger
from .types import CalibrationReport, TablePoint

log = get_logger("homography")

MIN_POINTS = 4
RECOMMENDED_POINTS = 9


class CalibrationError(RuntimeError):
    """Calibration absente, invalide ou insuffisamment précise."""


# --------------------------------------------------------------------- utils


def _as_array(points: Sequence[Sequence[float]], name: str) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationError(f"{name}: attendu une liste de paires, reçu shape={arr.shape}")
    return arr


def check_not_collinear(points: np.ndarray, min_area: float = 1e-9) -> None:
    """Vérifie que les points ne sont pas (quasi) tous alignés.

    Un jeu colinéaire produit une homographie dégénérée que cv2 accepte parfois
    silencieusement. On teste l'étendue via les valeurs singulières des points
    centrés: si la 2e est négligeable devant la 1re, tout est sur une droite.
    """
    if len(points) < 3:
        raise CalibrationError("Au moins 3 points sont nécessaires pour tester la colinéarité")
    centered = points - points.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    if sv[0] < min_area:
        raise CalibrationError("Points dégénérés: tous confondus")
    ratio = float(sv[1] / sv[0])
    if ratio < 1e-3:
        raise CalibrationError(
            f"Points colinéaires (ratio de valeurs singulières {ratio:.2e} < 1e-3). "
            "Répartis les points en grille sur la table, pas en ligne."
        )
    log.debug("Test colinéarité OK (ratio=%.4f)", ratio)


def pixel_to_table(H: np.ndarray, u_px: float, v_px: float) -> TablePoint:
    """Applique H à un pixel. Retourne (x, y) en mètres."""
    if H is None:
        raise CalibrationError("Homographie absente")
    src = np.array([[[float(u_px), float(v_px)]]], dtype=np.float64)
    dst = cv2.perspectiveTransform(src, np.asarray(H, dtype=np.float64))
    return TablePoint(x_m=float(dst[0, 0, 0]), y_m=float(dst[0, 0, 1]))


def table_to_pixel(H: np.ndarray, x_m: float, y_m: float) -> Tuple[float, float]:
    """Transformation inverse: (x, y) mètres -> (u, v) pixels."""
    H_inv = np.linalg.inv(np.asarray(H, dtype=np.float64))
    src = np.array([[[float(x_m), float(y_m)]]], dtype=np.float64)
    dst = cv2.perspectiveTransform(src, H_inv)
    return float(dst[0, 0, 0]), float(dst[0, 0, 1])


def pixels_to_table_batch(H: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Transforme un tableau (N,2) de pixels en (N,2) mètres."""
    src = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(src, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


# ----------------------------------------------------------------- ajustement


@dataclass
class HomographyFit:
    """Résultat d'un ajustement d'homographie."""

    H: np.ndarray
    report: CalibrationReport


def fit_homography(
    pixel_points: Sequence[Sequence[float]],
    table_points_m: Sequence[Sequence[float]],
    ransac_reproj_threshold_m: float = 0.005,
) -> HomographyFit:
    """Calcule H (pixels -> mètres) par RANSAC et mesure l'erreur en mètres.

    Args:
        pixel_points: liste de (u, v) en pixels.
        table_points_m: liste de (x, y) en MÈTRES, dans le frame de base robot.
        ransac_reproj_threshold_m: seuil inlier RANSAC, exprimé dans l'espace
            destination, donc en mètres (et non en pixels).
    """
    src = _as_array(pixel_points, "pixel_points")
    dst = _as_array(table_points_m, "table_points_m")

    if len(src) != len(dst):
        raise CalibrationError(f"Nombre de points incohérent: {len(src)} pixels vs {len(dst)} table")
    if len(src) < MIN_POINTS:
        raise CalibrationError(f"Au moins {MIN_POINTS} correspondances requises, reçu {len(src)}")
    if len(src) < RECOMMENDED_POINTS:
        log.warning(
            "Seulement %d points: %d à 16 recommandés, répartis en grille couvrant "
            "toute la zone de travail (les coins surtout).",
            len(src),
            RECOMMENDED_POINTS,
        )

    check_not_collinear(src)
    check_not_collinear(dst)

    H, mask = cv2.findHomography(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_reproj_threshold_m)
    )
    if H is None:
        raise CalibrationError(
            "cv2.findHomography a échoué: vérifie l'ordre et l'appariement des points."
        )

    inlier_mask = (mask.ravel().astype(int) if mask is not None else np.ones(len(src), dtype=int))
    report = evaluate_homography(H, src, dst, inlier_mask)
    return HomographyFit(H=np.asarray(H, dtype=np.float64), report=report)


def evaluate_homography(
    H: np.ndarray,
    pixel_points: np.ndarray,
    table_points_m: np.ndarray,
    inlier_mask: Optional[np.ndarray] = None,
) -> CalibrationReport:
    """Erreurs de reprojection, en mètres, sur l'ensemble des points fournis."""
    predicted = pixels_to_table_batch(H, pixel_points)
    errors = np.linalg.norm(predicted - np.asarray(table_points_m, dtype=np.float64), axis=1)

    if inlier_mask is None:
        inlier_mask = np.ones(len(errors), dtype=int)
    inlier_mask = np.asarray(inlier_mask, dtype=int).ravel()

    return CalibrationReport(
        n_points=int(len(errors)),
        n_inliers=int(inlier_mask.sum()),
        mean_err_m=float(np.mean(errors)),
        median_err_m=float(np.median(errors)),
        rms_err_m=float(np.sqrt(np.mean(errors ** 2))),
        max_err_m=float(np.max(errors)),
        per_point_err_m=[float(e) for e in errors],
        inlier_mask=[int(i) for i in inlier_mask],
    )


# ------------------------------------------------------------------ stockage


def save_homography(
    H: np.ndarray,
    npy_path: str,
    yaml_path: str,
    report: CalibrationReport,
    metadata: Optional[dict] = None,
) -> None:
    """Écrit H en .npy et les métadonnées + métriques en .yaml."""
    os.makedirs(os.path.dirname(os.path.abspath(npy_path)), exist_ok=True)
    np.save(npy_path, np.asarray(H, dtype=np.float64))

    doc = {
        "homography_npy": os.path.abspath(npy_path),
        "units": {"input": "pixels", "output": "meters"},
        "H": [[float(v) for v in row] for row in np.asarray(H)],
        "metrics": report.as_dict(),
    }
    if metadata:
        doc["metadata"] = metadata

    os.makedirs(os.path.dirname(os.path.abspath(yaml_path)), exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)

    log.info("Homographie écrite: %s", npy_path)
    log.info("Métadonnées écrites: %s", yaml_path)


def load_homography(
    npy_path: str,
    meta_yaml_path: Optional[str] = None,
    max_rms_err_m: Optional[float] = None,
    max_err_m: Optional[float] = None,
) -> np.ndarray:
    """Charge H et refuse une calibration absente, invalide ou trop imprécise.

    Le code de production DOIT passer par ici: c'est le seul endroit qui
    garantit qu'aucun mouvement ne part d'une calibration douteuse.
    """
    if not os.path.isfile(npy_path):
        raise CalibrationError(
            f"Calibration absente: {npy_path}. Lance d'abord scripts/calibrate_homography.py."
        )

    H = np.load(npy_path)
    if H.shape != (3, 3):
        raise CalibrationError(f"Homographie invalide: shape {H.shape}, attendu (3, 3)")
    if not np.all(np.isfinite(H)):
        raise CalibrationError("Homographie invalide: valeurs non finies (NaN/inf)")
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise CalibrationError("Homographie invalide: déterminant quasi nul (dégénérée)")

    if meta_yaml_path and os.path.isfile(meta_yaml_path):
        with open(meta_yaml_path, "r", encoding="utf-8") as f:
            meta = yaml.safe_load(f) or {}
        metrics = meta.get("metrics", {})
        rms = metrics.get("rms_err_m")
        emax = metrics.get("max_err_m")

        if max_rms_err_m is not None and rms is not None and rms > max_rms_err_m:
            raise CalibrationError(
                f"CALIBRATION_INACCURATE: RMS {rms * 1000:.2f} mm > seuil {max_rms_err_m * 1000:.2f} mm. "
                "Recalibre avant tout mouvement."
            )
        if max_err_m is not None and emax is not None and emax > max_err_m:
            raise CalibrationError(
                f"CALIBRATION_INACCURATE: erreur max {emax * 1000:.2f} mm > seuil {max_err_m * 1000:.2f} mm."
            )
        if rms is not None:
            log.info("Calibration chargée (RMS %.2f mm, max %.2f mm)", rms * 1000, (emax or 0) * 1000)
    else:
        log.warning(
            "Pas de métadonnées de calibration (%s): impossible de vérifier la précision.",
            meta_yaml_path,
        )

    return np.asarray(H, dtype=np.float64)


def load_calibration_points(yaml_path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Charge les correspondances depuis un YAML.

    Format attendu (voir config/calibration_points.example.yaml):
        units: {pixel: px, table: m}
        points:
          - {u_px: 320.0, v_px: 240.0, x_m: 0.20, y_m: 0.00, label: "P1"}
    """
    if not os.path.isfile(yaml_path):
        raise CalibrationError(f"Fichier de points introuvable: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}

    units = doc.get("units", {})
    table_unit = str(units.get("table", "m")).lower()
    if table_unit not in ("m", "meter", "meters"):
        # Refus explicite: mélanger mm et m est la première cause d'erreur
        # silencieuse de facteur 1000 sur ce genre de pipeline.
        raise CalibrationError(
            f"units.table doit valoir 'm' (mètres), reçu {table_unit!r}. "
            "Convertis tes mesures en mètres dans le YAML, pas dans le code."
        )

    points = doc.get("points") or []
    if len(points) < MIN_POINTS:
        raise CalibrationError(f"Au moins {MIN_POINTS} points requis, {len(points)} trouvés")

    pixels, table = [], []
    for i, p in enumerate(points):
        try:
            pixels.append([float(p["u_px"]), float(p["v_px"])])
            table.append([float(p["x_m"]), float(p["y_m"])])
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationError(f"Point #{i} invalide ({p!r}): {exc}") from exc

    labels = [str(p.get("label", f"P{i}")) for i, p in enumerate(points)]
    meta = {
        "source": os.path.abspath(yaml_path),
        "labels": labels,
        "base_frame": doc.get("base_frame"),
        "image_width": doc.get("image_width"),
        "image_height": doc.get("image_height"),
        "notes": doc.get("notes", ""),
    }
    return np.array(pixels), np.array(table), meta
