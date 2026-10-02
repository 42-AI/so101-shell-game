#!/usr/bin/env python3
"""Point d'entrée du cycle pick-and-place.

Par défaut le script est en DRY-RUN: toute la logique s'exécute (caméra,
détection, homographie, contrôles de workspace, machine à états) mais aucune
commande n'est envoyée au robot. Il faut --execute pour bouger.

Exemples:
    # 1. valider la pipeline sans robot
    python3 scripts/run_pick_place.py --robot mock

    # 2. exécuter réellement, un seul cycle
    python3 scripts/run_pick_place.py --robot moveit --execute --cycles 1
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import _bootstrap  # noqa: F401

from so101_ball_pick.ball_detector import BallDetector, DetectorConfig, TemporalStabilizer
from so101_ball_pick.camera import build_camera
from so101_ball_pick.config import load_app_config
from so101_ball_pick.homography import load_homography
from so101_ball_pick.logger import close_logging, log_event, setup_logging
from so101_ball_pick.mock_robot import MockRobot
from so101_ball_pick.state_machine import PickPlaceConfig, PickPlaceStateMachine
from so101_ball_pick.verifier import OverheadVerifier
from so101_ball_pick.workspace import Workspace


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", default=None)
    p.add_argument("--robot", choices=["mock", "moveit"], default="mock")
    p.add_argument("--execute", action="store_true",
                   help="Envoie réellement les commandes. Sans ce flag: dry-run.")
    p.add_argument("--cycles", type=int, default=1, help="Nombre maximal de cycles")
    p.add_argument("--no-verify", action="store_true", help="Désactive la vérification visuelle")
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--log-file", default=None, help="Journal JSONL (défaut: outputs/logs/run_*.jsonl)")
    return p.parse_args()


def build_robot(kind: str, cfg, workspace: Workspace):
    if kind == "mock":
        return MockRobot(home_pose=workspace.home_pose, motion_delay_s=0.05)
    from so101_ball_pick.moveit_robot import MoveItRobot

    return MoveItRobot(cfg.robot)


def print_summary(results) -> None:
    print()
    print("=" * 72)
    print("RÉSUMÉ")
    print("=" * 72)
    for i, r in enumerate(results, 1):
        xy = f"({r.ball_xy.x_m:+.4f}, {r.ball_xy.y_m:+.4f}) m" if r.ball_xy else "n/a"
        print(f"Cycle {i}: {'SUCCÈS' if r.success else 'ÉCHEC'}  "
              f"[{r.reason.value}]  balle={xy}")
        print(f"         prise={r.grasp_check.value}  dépôt={r.place_check.value}")
        if r.message:
            print(f"         {r.message}")
    n_ok = sum(1 for r in results if r.success)
    print("-" * 72)
    print(f"{n_ok}/{len(results)} cycles réussis")
    print("=" * 72)


def main() -> int:
    args = parse_args()
    dry_run = not args.execute

    log_file = args.log_file or os.path.join(
        "outputs", "logs", f"run_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    setup_logging(args.log_level, log_file)

    camera = None
    robot = None
    try:
        cfg = load_app_config(args.config_dir)
        calib = cfg.pick_place["calibration"]

        # Garde-fou n°1: pas de calibration valide -> pas de mouvement.
        H = load_homography(
            cfg.homography_npy, cfg.homography_yaml,
            max_rms_err_m=calib.get("max_rms_err_m"),
            max_err_m=calib.get("max_err_m"),
        )

        # Garde-fou n°2: workspace cohérent, validé à la construction.
        workspace = Workspace.from_config(cfg.workspace, cfg.robot)

        detector = BallDetector(DetectorConfig.from_config(cfg.vision["detector"]))
        stabilizer = TemporalStabilizer.from_config(cfg.vision["stabilizer"])
        pp_cfg = PickPlaceConfig(cfg.pick_place)

        camera = build_camera(cfg.vision["camera"])
        camera.open()

        verifier = None
        if not args.no_verify:
            verifier = OverheadVerifier.from_config(
                camera, detector, cfg.pick_place["verification"], debug_dir=cfg.debug_dir
            )

        robot = build_robot(args.robot, cfg, workspace)

        mode = "DRY-RUN (aucune commande envoyée)" if dry_run else "EXÉCUTION RÉELLE"
        print()
        print("=" * 72)
        print(f"MODE          : {mode}")
        print(f"Adaptateur    : {args.robot}")
        print(f"Frame         : {cfg.base_frame}")
        print(f"Cycles max    : {args.cycles}   retries max: {workspace.max_retries}")
        print(f"Vérification  : {'désactivée' if verifier is None else 'caméra overhead'}")
        print(f"Journal       : {log_file}")
        print("=" * 72)

        if not dry_run:
            print("\nLe bras VA BOUGER. Dégage la zone et garde l'arrêt d'urgence à portée.")
            if input("Confirmer ? [tape 'oui'] : ").strip().lower() != "oui":
                print("Annulé.")
                return 0

        robot.connect()
        log_event("run_start", robot=args.robot, dry_run=dry_run, cycles=args.cycles)

        machine = PickPlaceStateMachine(
            camera=camera,
            detector=detector,
            stabilizer=stabilizer,
            homography=H,
            workspace=workspace,
            robot=robot,
            verifier=verifier,
            config=pp_cfg,
            dry_run=dry_run,
            # V2: passer ici un provider ArUco/AprilTag pour un carré mobile.
            target_provider=None,
        )

        results = machine.run(max_cycles=args.cycles)
        print_summary(results)
        return 0 if all(r.success for r in results) else 3

    except KeyboardInterrupt:
        print("\nInterruption clavier: arrêt du robot.")
        if robot is not None:
            robot.stop()
        return 130
    except Exception as exc:
        print(f"\nERREUR: {exc}", file=sys.stderr)
        if robot is not None:
            robot.stop()
        return 1
    finally:
        if robot is not None:
            try:
                robot.disconnect()
            except Exception:
                pass
        if camera is not None:
            camera.close()
        close_logging()


if __name__ == "__main__":
    sys.exit(main())
