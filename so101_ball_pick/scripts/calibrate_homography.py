#!/usr/bin/env python3
"""Calcule l'homographie image -> table à partir de correspondances YAML.

Aucun mouvement robot. Lit un fichier de points, ajuste H par RANSAC, publie
un rapport d'erreur complet et échoue si la précision est insuffisante.

Exemple:
    python3 scripts/calibrate_homography.py \
        --points config/calibration_points.example.yaml \
        --max-rms-mm 5.0
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import _bootstrap  # noqa: F401
import numpy as np

from so101_ball_pick.config import PROJECT_ROOT, load_app_config, resolve_path
from so101_ball_pick.homography import (
    CalibrationError,
    fit_homography,
    load_calibration_points,
    save_homography,
)
from so101_ball_pick.logger import setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points", required=True, help="YAML de correspondances (voir l'exemple fourni)")
    p.add_argument("--config-dir", default=None, help="Répertoire de configuration")
    p.add_argument("--out-npy", default=None, help="Chemin de sortie .npy (défaut: pick_place.yaml)")
    p.add_argument("--out-yaml", default=None, help="Chemin de sortie .yaml (défaut: pick_place.yaml)")
    p.add_argument("--ransac-threshold-mm", type=float, default=5.0,
                   help="Seuil inlier RANSAC en MILLIMÈTRES (converti en m en interne)")
    p.add_argument("--max-rms-mm", type=float, default=5.0,
                   help="Échec si le RMS dépasse cette valeur, en millimètres")
    p.add_argument("--max-err-mm", type=float, default=10.0,
                   help="Échec si l'erreur max dépasse cette valeur, en millimètres")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def print_report(labels, report, per_point_err_m) -> None:
    """Affiche le détail par point, en millimètres pour la lisibilité."""
    print()
    print("=" * 72)
    print("RAPPORT DE CALIBRATION")
    print("=" * 72)
    print(f"{'Point':<10} {'erreur (mm)':>14} {'statut':>12}")
    print("-" * 72)
    for i, label in enumerate(labels):
        status = "INLIER" if report.inlier_mask[i] else "OUTLIER"
        marker = "" if report.inlier_mask[i] else "   <-- à vérifier"
        print(f"{label:<10} {per_point_err_m[i] * 1000:>14.2f} {status:>12}{marker}")
    print("-" * 72)
    print(f"Points          : {report.n_points}")
    print(f"Inliers RANSAC  : {report.n_inliers} / {report.n_points}")
    print()
    print(f"{'métrique':<12} {'mètres':>14} {'millimètres':>14}")
    for name, value in (
        ("moyenne", report.mean_err_m),
        ("médiane", report.median_err_m),
        ("RMS", report.rms_err_m),
        ("maximum", report.max_err_m),
    ):
        print(f"{name:<12} {value:>14.6f} {value * 1000:>14.2f}")
    print("=" * 72)


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)

    try:
        cfg = load_app_config(args.config_dir)
        out_npy = resolve_path(args.out_npy) if args.out_npy else cfg.homography_npy
        out_yaml = resolve_path(args.out_yaml) if args.out_yaml else cfg.homography_yaml

        pixels, table_m, meta = load_calibration_points(resolve_path(args.points))
        print(f"\n{len(pixels)} correspondances chargées depuis {args.points}")

        # Cohérence de frame: une calibration faite dans un autre repère que
        # celui du robot produirait des mouvements silencieusement faux.
        if meta.get("base_frame") and meta["base_frame"] != cfg.base_frame:
            raise CalibrationError(
                f"base_frame du fichier de points ({meta['base_frame']!r}) != "
                f"robot.yaml ({cfg.base_frame!r})"
            )

        fit = fit_homography(
            pixels, table_m, ransac_reproj_threshold_m=args.ransac_threshold_mm / 1000.0
        )
        print_report(meta["labels"], fit.report, fit.report.per_point_err_m)

        max_rms_m = args.max_rms_mm / 1000.0
        max_err_m = args.max_err_mm / 1000.0
        failures = []
        if fit.report.rms_err_m > max_rms_m:
            failures.append(
                f"RMS {fit.report.rms_err_m * 1000:.2f} mm > seuil {args.max_rms_mm:.2f} mm"
            )
        if fit.report.max_err_m > max_err_m:
            failures.append(
                f"erreur max {fit.report.max_err_m * 1000:.2f} mm > seuil {args.max_err_mm:.2f} mm"
            )

        if failures:
            print("\nCALIBRATION REFUSÉE:")
            for f in failures:
                print(f"  - {f}")
            print(
                "\nPistes: ajoute des points dans les coins, vérifie l'appariement\n"
                "pixel/robot point par point, refais les points marqués OUTLIER,\n"
                "et assure-toi que la caméra n'a pas bougé pendant la campagne."
            )
            return 2

        save_homography(
            fit.H, out_npy, out_yaml, fit.report,
            metadata={
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "points_file": meta["source"],
                "base_frame": cfg.base_frame,
                "image_width": meta.get("image_width"),
                "image_height": meta.get("image_height"),
                "labels": meta["labels"],
                "thresholds": {"max_rms_mm": args.max_rms_mm, "max_err_mm": args.max_err_mm},
            },
        )

        print("\nCALIBRATION ACCEPTÉE")
        print(f"  H      : {os.path.relpath(out_npy, PROJECT_ROOT)}")
        print(f"  méta   : {os.path.relpath(out_yaml, PROJECT_ROOT)}")
        print("\nMatrice H (pixels -> mètres):")
        with np.printoptions(precision=8, suppress=False):
            print(fit.H)
        print("\nÉtape suivante: python3 scripts/validate_calibration.py")
        return 0

    except CalibrationError as exc:
        print(f"\nERREUR DE CALIBRATION: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\nERREUR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
