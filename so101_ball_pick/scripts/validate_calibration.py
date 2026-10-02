#!/usr/bin/env python3
"""Valide une calibration existante. NE BOUGE RIEN par défaut.

Sans --allow-motion: se contente de détecter la balle, de convertir sa
position en mètres et d'afficher la cible. Aucune commande n'est émise.

Avec --allow-motion: effectue UNIQUEMENT une approche au-dessus du point, à
z_safe. Ce script ne descend JAMAIS vers la table — aucune option ne le permet.

Exemples:
    python3 scripts/validate_calibration.py
    python3 scripts/validate_calibration.py --pixel 640 360
    python3 scripts/validate_calibration.py --allow-motion --robot mock
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

from so101_ball_pick.ball_detector import BallDetector, DetectorConfig, TemporalStabilizer
from so101_ball_pick.camera import build_camera
from so101_ball_pick.config import load_app_config
from so101_ball_pick.homography import load_homography, pixel_to_table, table_to_pixel
from so101_ball_pick.logger import setup_logging
from so101_ball_pick.mock_robot import MockRobot
from so101_ball_pick.types import Pose6D, TablePoint
from so101_ball_pick.workspace import Workspace


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", default=None)
    p.add_argument("--pixel", nargs=2, type=float, metavar=("U", "V"),
                   help="Valide un pixel donné au lieu d'utiliser la caméra")
    p.add_argument("--allow-motion", action="store_true",
                   help="AUTORISE une approche au-dessus du point, à z_safe uniquement")
    p.add_argument("--robot", choices=["mock", "moveit"], default="mock",
                   help="Adaptateur robot utilisé si --allow-motion")
    p.add_argument("--frames", type=int, default=20, help="Frames analysées pour stabiliser")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def build_robot(kind: str, robot_cfg: dict, home: Pose6D):
    if kind == "mock":
        return MockRobot(home_pose=home)
    from so101_ball_pick.moveit_robot import MoveItRobot

    return MoveItRobot(robot_cfg)


def detect_pixel(cfg, frames: int):
    """Détecte la balle et retourne (u, v) stabilisé, ou None."""
    detector = BallDetector(DetectorConfig.from_config(cfg.vision["detector"]))
    stabilizer = TemporalStabilizer.from_config(cfg.vision["stabilizer"])
    camera = build_camera(cfg.vision["camera"])

    try:
        camera.open()
        for _ in range(frames):
            frame, ts = camera.read()
            stabilizer.push(detector.detect(frame, ts))
        stable = stabilizer.result()
    finally:
        camera.close()

    if not stable.ok:
        print(f"Détection non stabilisée: {stable.reason}")
        return None
    print(f"Balle stable: ({stable.u_px:.1f}, {stable.v_px:.1f}) px  "
          f"std=({stable.std_u_px:.2f}, {stable.std_v_px:.2f}) px  n={stable.n_samples}")
    return stable.u_px, stable.v_px


def main() -> int:
    args = parse_args()
    setup_logging(args.log_level)

    try:
        cfg = load_app_config(args.config_dir)
        calib = cfg.pick_place["calibration"]

        # Le chargement applique les seuils de précision: une calibration trop
        # imprécise fait échouer ici, avant toute idée de mouvement.
        H = load_homography(
            cfg.homography_npy, cfg.homography_yaml,
            max_rms_err_m=calib.get("max_rms_err_m"),
            max_err_m=calib.get("max_err_m"),
        )
        workspace = Workspace.from_config(cfg.workspace, cfg.robot)

        if args.pixel:
            uv = (float(args.pixel[0]), float(args.pixel[1]))
            print(f"Pixel fourni: ({uv[0]:.1f}, {uv[1]:.1f})")
        else:
            uv = detect_pixel(cfg, args.frames)
            if uv is None:
                return 1

        point: TablePoint = pixel_to_table(H, uv[0], uv[1])
        u_back, v_back = table_to_pixel(H, point.x_m, point.y_m)
        roundtrip_px = ((u_back - uv[0]) ** 2 + (v_back - uv[1]) ** 2) ** 0.5

        print()
        print("=" * 64)
        print("RÉSULTAT DE VALIDATION")
        print("=" * 64)
        print(f"pixel            : ({uv[0]:.1f}, {uv[1]:.1f}) px")
        print(f"cible table      : x = {point.x_m:+.4f} m   y = {point.y_m:+.4f} m")
        print(f"                   x = {point.x_m * 1000:+.1f} mm  y = {point.y_m * 1000:+.1f} mm")
        print(f"frame            : {cfg.base_frame}")
        print(f"z_safe           : {workspace.z_safe_m:.4f} m")
        print(f"aller-retour H   : {roundtrip_px:.4f} px (doit être ~0)")

        check = workspace.check_point(point)
        print(f"workspace        : {'OK' if check.ok else check.code} — {check.detail}")
        print("=" * 64)

        if not check.ok:
            print("\nCible hors zone de travail: aucun mouvement ne sera proposé.")
            return 2

        if not args.allow_motion:
            print("\nAucun mouvement effectué (mode lecture seule).")
            print("Pour une approche au-dessus du point, à z_safe: ajoute --allow-motion")
            return 0

        # ------------------------------------------------------------------
        # Zone de mouvement. Uniquement une approche à z_safe. Ce script ne
        # descend jamais: pas de z_grasp, pas de move_cartesian_vertical.
        # ------------------------------------------------------------------
        grasp = cfg.pick_place["grasp_orientation"]
        target_pose = Pose6D(
            point.x_m, point.y_m, workspace.z_safe_m,
            float(grasp["roll_rad"]), float(grasp["pitch_rad"]), float(grasp["yaw_rad"]),
        )
        pose_check = workspace.check_pose(target_pose)
        if not pose_check.ok:
            print(f"\nPose refusée: {pose_check.code} — {pose_check.detail}")
            return 2

        print(f"\nApproche demandée (adaptateur: {args.robot}): {target_pose}")
        print("Le bras va se placer AU-DESSUS du point, à z_safe. Aucune descente.")
        answer = input("Confirmer ? [tape 'oui'] : ").strip().lower()
        if answer != "oui":
            print("Annulé.")
            return 0

        robot = build_robot(args.robot, cfg.robot, workspace.home_pose or target_pose)
        try:
            robot.connect()
            result = robot.move_to(target_pose, workspace.clamp_speed(0.1))
            if result.ok:
                actual = robot.get_current_pose()
                print(f"\nApproche terminée. Pose courante: {actual}")
                print(
                    "\nMesure maintenant l'écart entre la pointe de la pince et la balle:\n"
                    "  - écart constant dans une direction -> décalage d'origine du repère,\n"
                    "  - écart croissant vers les bords    -> homographie à refaire avec\n"
                    "    plus de points dans les coins."
                )
            else:
                print(f"\nMouvement échoué: {result.code} — {result.detail}")
                return 1
        finally:
            robot.stop()
            robot.disconnect()
        return 0

    except Exception as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
