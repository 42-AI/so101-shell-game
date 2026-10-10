#!/usr/bin/env python3
"""Visualisation et réglage de la détection de balle. Aucun mouvement robot.

Modes:
    --tune          curseurs HSV interactifs pour régler vision.yaml
    --pick-points   clic gauche = affiche/enregistre les coordonnées pixel
                    (sert à relever les points de calibration et les coins du
                    carré cible pour verification.target_polygon_px)

Touches: q ou ESC = quitter, s = sauvegarder frame+masque, p = imprimer la
config HSV courante, espace = geler/dégeler l'image.
"""

from __future__ import annotations

import argparse
import os
import sys

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from so101_ball_pick.ball_detector import BallDetector, DetectorConfig, HsvRange, TemporalStabilizer
from so101_ball_pick.camera import build_camera, save_debug_frame
from so101_ball_pick.config import load_app_config
from so101_ball_pick.homography import load_homography, pixel_to_table
from so101_ball_pick.logger import setup_logging

WINDOW = "detection (q/ESC pour quitter)"
MASK_WINDOW = "masque HSV"
TUNE_WINDOW = "reglage HSV"

_clicked_points: list = []


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", default=None)
    p.add_argument("--tune", action="store_true", help="Curseurs HSV interactifs")
    p.add_argument("--pick-points", action="store_true", help="Relevé de coordonnées au clic")
    p.add_argument("--show-table-coords", action="store_true",
                   help="Affiche aussi (x,y) en mètres si une calibration existe")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def on_mouse(event, x, y, flags, param) -> None:
    """Enregistre les clics gauches comme points de référence."""
    if event == cv2.EVENT_LBUTTONDOWN:
        _clicked_points.append((float(x), float(y)))
        H = param.get("H")
        line = f"[{len(_clicked_points):02d}] u_px: {x}.0   v_px: {y}.0"
        if H is not None:
            point = pixel_to_table(H, x, y)
            line += f"   ->   x_m: {point.x_m:.4f}   y_m: {point.y_m:.4f}"
        print(line)


def build_tune_window(ranges) -> None:
    """Crée un jeu de curseurs par intervalle HSV configuré."""
    cv2.namedWindow(TUNE_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(TUNE_WINDOW, 480, 90 + 190 * len(ranges))
    for i, rng in enumerate(ranges):
        for name, value, maximum in (
            ("h_min", rng.h_min, 179), ("h_max", rng.h_max, 179),
            ("s_min", rng.s_min, 255), ("s_max", rng.s_max, 255),
            ("v_min", rng.v_min, 255), ("v_max", rng.v_max, 255),
        ):
            cv2.createTrackbar(f"{i}:{name}", TUNE_WINDOW, int(value), maximum, lambda _v: None)


def read_tune_window(n_ranges: int):
    """Relit les curseurs et reconstruit les intervalles."""
    out = []
    for i in range(n_ranges):
        values = [cv2.getTrackbarPos(f"{i}:{n}", TUNE_WINDOW)
                  for n in ("h_min", "h_max", "s_min", "s_max", "v_min", "v_max")]
        out.append(HsvRange.from_list(values))
    return out


def print_hsv_yaml(ranges) -> None:
    """Affiche la config prête à coller dans vision.yaml."""
    print("\n# À coller dans config/vision.yaml sous detector:")
    print("  hsv_ranges:")
    for rng in ranges:
        print(f"    - [{rng.h_min}, {rng.h_max}, {rng.s_min}, {rng.s_max}, {rng.v_min}, {rng.v_max}]")
    print()


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)

    cfg = load_app_config(args.config_dir)
    det_cfg = DetectorConfig.from_config(cfg.vision["detector"])
    detector = BallDetector(det_cfg)
    stabilizer = TemporalStabilizer.from_config(cfg.vision["stabilizer"])
    save_dir = args.save_dir or cfg.debug_dir

    # La calibration est optionnelle ici: ce script doit rester utilisable
    # AVANT toute calibration.
    H = None
    if args.show_table_coords or args.pick_points:
        try:
            H = load_homography(cfg.homography_npy, cfg.homography_yaml)
            print(f"Calibration chargée: {cfg.homography_npy}")
        except Exception as exc:
            print(f"(pas de calibration utilisable: {exc})")

    if args.tune:
        build_tune_window(det_cfg.hsv_ranges)

    camera = build_camera(cfg.vision["camera"])
    frozen_frame = None

    try:
        camera.open()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.namedWindow(MASK_WINDOW, cv2.WINDOW_NORMAL)
        if args.pick_points:
            cv2.setMouseCallback(WINDOW, on_mouse, {"H": H})
            print("\nMode relevé: clic gauche sur un point pour lire ses coordonnées.\n")

        while True:
            if frozen_frame is None:
                frame, ts = camera.read()
            else:
                frame, ts = frozen_frame

            if args.tune:
                detector.cfg.hsv_ranges = read_tune_window(len(det_cfg.hsv_ranges))

            det = detector.detect(frame, ts)
            stabilizer.push(det)
            stable = stabilizer.result()

            canvas = detector.draw_debug(frame, det)

            status = f"stable: {'OUI' if stable.ok else 'non'} ({stable.reason})"
            cv2.putText(canvas, status, (10, canvas.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(canvas, status, (10, canvas.shape[0] - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if stable.ok else (0, 165, 255), 1)

            if H is not None and det.found:
                point = pixel_to_table(H, det.u_px, det.v_px)
                text = f"table: x={point.x_m:+.4f} m  y={point.y_m:+.4f} m  ({cfg.base_frame})"
                cv2.putText(canvas, text, (10, canvas.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(canvas, text, (10, canvas.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

            for i, (u, v) in enumerate(_clicked_points):
                cv2.drawMarker(canvas, (int(u), int(v)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
                cv2.putText(canvas, str(i + 1), (int(u) + 8, int(v) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

            cv2.imshow(WINDOW, canvas)
            if det.debug_mask is not None:
                cv2.imshow(MASK_WINDOW, det.debug_mask)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                save_debug_frame(canvas, save_dir, "detect")
                if det.debug_mask is not None:
                    save_debug_frame(
                        cv2.cvtColor(det.debug_mask, cv2.COLOR_GRAY2BGR), save_dir, "mask"
                    )
            if key == ord("p"):
                print_hsv_yaml(detector.cfg.hsv_ranges)
            if key == ord(" "):
                frozen_frame = None if frozen_frame is not None else (frame, ts)
                print("Image dégelée" if frozen_frame is None else "Image gelée")

        if args.tune:
            print_hsv_yaml(detector.cfg.hsv_ranges)
        if _clicked_points:
            print("\n# Points relevés (format polygone pixel):")
            for u, v in _clicked_points:
                print(f"    - [{int(u)}, {int(v)}]")
        return 0

    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        return 1
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
