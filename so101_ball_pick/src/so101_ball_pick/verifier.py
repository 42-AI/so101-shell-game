"""Vérification visuelle de la prise et du dépôt.

Principe directeur: on ne conclut JAMAIS "prise réussie" simplement parce que
la balle n'est plus détectée. Le bras lui-même occulte la zone source. On
distingue donc explicitement trois issues: VERIFIED, FAILED, UNCERTAIN, et on
laisse la machine à états décider quoi faire d'un UNCERTAIN.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ball_detector import BallDetector
from .camera import CameraSource
from .logger import get_logger, log_event
from .types import BallDetection, VerificationStatus

log = get_logger("verifier")


@dataclass
class VerificationOutcome:
    """Issue d'une vérification, avec de quoi la déboguer a posteriori."""

    status: VerificationStatus
    detail: str = ""
    detection: Optional[BallDetection] = None
    n_frames: int = 0

    def __bool__(self) -> bool:
        return self.status is VerificationStatus.VERIFIED


class VerifierInterface(ABC):
    """Interface de vérification, pour brancher une caméra poignet en V2."""

    @abstractmethod
    def verify_grasp(self, source_uv_px: Tuple[float, float]) -> VerificationOutcome: ...

    @abstractmethod
    def verify_place(self) -> VerificationOutcome: ...


class OverheadVerifier(VerifierInterface):
    """Vérification depuis la caméra zénithale.

    Args:
        camera: source d'images déjà ouverte.
        detector: détecteur de balle (mêmes paramètres HSV que la détection).
        target_polygon_px: sommets du carré cible dans l'image, en pixels.
        source_radius_px: rayon autour de la position de saisie considéré
            comme "zone source".
        n_frames: nombre de frames analysées par vérification.
        settle_time_s: attente avant analyse (le bras doit s'être retiré).
        min_agreement: fraction de frames devant être d'accord pour conclure.
        occlusion_ratio: si la zone source est sombre/masquée au-delà de ce
            ratio, on renvoie UNCERTAIN au lieu de conclure.
    """

    def __init__(
        self,
        camera: CameraSource,
        detector: BallDetector,
        target_polygon_px: Sequence[Sequence[float]],
        source_radius_px: float = 40.0,
        n_frames: int = 7,
        settle_time_s: float = 0.5,
        min_agreement: float = 0.7,
        occlusion_ratio: float = 0.6,
        debug_dir: Optional[str] = None,
    ) -> None:
        if len(target_polygon_px) < 3:
            raise ValueError("target_polygon_px doit contenir au moins 3 sommets")
        self.camera = camera
        self.detector = detector
        self.polygon = np.array(target_polygon_px, dtype=np.float32).reshape(-1, 1, 2)
        self.source_radius_px = float(source_radius_px)
        self.n_frames = int(n_frames)
        self.settle_time_s = float(settle_time_s)
        self.min_agreement = float(min_agreement)
        self.occlusion_ratio = float(occlusion_ratio)
        self.debug_dir = debug_dir

    @classmethod
    def from_config(cls, camera, detector, cfg: dict, debug_dir: Optional[str] = None):
        """Construit depuis la section `verification:` de pick_place.yaml."""
        return cls(
            camera=camera,
            detector=detector,
            target_polygon_px=cfg["target_polygon_px"],
            source_radius_px=cfg.get("source_radius_px", 40.0),
            n_frames=cfg.get("n_frames", 7),
            settle_time_s=cfg.get("settle_time_s", 0.5),
            min_agreement=cfg.get("min_agreement", 0.7),
            occlusion_ratio=cfg.get("occlusion_ratio", 0.6),
            debug_dir=debug_dir,
        )

    # ------------------------------------------------------------- internes

    def _grab_detections(self) -> List[Tuple[np.ndarray, BallDetection]]:
        """Capture n_frames et détecte sur chacune."""
        out = []
        for _ in range(self.n_frames):
            frame, ts = self.camera.read()
            out.append((frame, self.detector.detect(frame, ts)))
        return out

    def _region_is_occluded(self, frame: np.ndarray, uv: Tuple[float, float]) -> bool:
        """Heuristique d'occultation par le bras.

        Le bras (métal/plastique sombre) fait chuter la luminance moyenne du
        disque source. Si la région est nettement plus sombre que le reste de
        l'image, on refuse de conclure.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (int(round(uv[0])), int(round(uv[1]))), int(self.source_radius_px), 255, -1)
        region_mean = float(cv2.mean(gray, mask=mask)[0])
        global_mean = float(gray.mean())
        if global_mean < 1e-6:
            return True
        ratio = region_mean / global_mean
        occluded = ratio < self.occlusion_ratio
        log.debug("Occultation zone source: ratio=%.2f seuil=%.2f -> %s",
                  ratio, self.occlusion_ratio, occluded)
        return occluded

    def _in_source_region(self, det: BallDetection, uv: Tuple[float, float]) -> bool:
        distance = float(np.hypot(det.u_px - uv[0], det.v_px - uv[1]))
        return distance <= self.source_radius_px

    def _in_target_polygon(self, det: BallDetection) -> bool:
        # cv2.pointPolygonTest: >0 dedans, =0 sur le bord, <0 dehors.
        return cv2.pointPolygonTest(self.polygon, (float(det.u_px), float(det.v_px)), False) >= 0

    def _save_debug(self, frame: np.ndarray, name: str) -> None:
        if not self.debug_dir:
            return
        import os

        os.makedirs(self.debug_dir, exist_ok=True)
        path = os.path.join(self.debug_dir, f"{name}_{int(time.time())}.png")
        cv2.imwrite(path, frame)
        log.info("Image de vérification: %s", path)

    # ------------------------------------------------------------ publiques

    def verify_grasp(self, source_uv_px: Tuple[float, float]) -> VerificationOutcome:
        """La balle a-t-elle quitté la zone source après fermeture + remontée ?

        VERIFIED  : la zone source est visible ET vide.
        FAILED    : la zone source est visible ET la balle y est toujours.
        UNCERTAIN : la zone est occultée par le bras, ou les frames se contredisent.
        """
        time.sleep(self.settle_time_s)
        samples = self._grab_detections()

        occluded = sum(1 for frame, _ in samples if self._region_is_occluded(frame, source_uv_px))
        still_there = sum(1 for _, det in samples if det.found and self._in_source_region(det, source_uv_px))
        n = len(samples)

        self._save_debug(self.detector.draw_debug(samples[-1][0], samples[-1][1]), "grasp_check")

        if occluded / n > 0.5:
            outcome = VerificationOutcome(
                VerificationStatus.UNCERTAIN,
                f"Zone source occultée sur {occluded}/{n} frames: retire le bras du champ "
                "avant de vérifier (augmente verification.settle_time_s ou éloigne la pose de retrait).",
                samples[-1][1], n,
            )
        elif still_there / n >= self.min_agreement:
            outcome = VerificationOutcome(
                VerificationStatus.FAILED,
                f"Balle toujours en zone source sur {still_there}/{n} frames: prise ratée.",
                samples[-1][1], n,
            )
        elif (n - still_there) / n >= self.min_agreement:
            outcome = VerificationOutcome(
                VerificationStatus.VERIFIED,
                f"Zone source visible et vide sur {n - still_there}/{n} frames.",
                samples[-1][1], n,
            )
        else:
            outcome = VerificationOutcome(
                VerificationStatus.UNCERTAIN,
                f"Frames contradictoires ({still_there}/{n} avec balle).",
                samples[-1][1], n,
            )

        log.info("Vérification prise: %s — %s", outcome.status.value, outcome.detail)
        log_event("verify_grasp", status=outcome.status.value, detail=outcome.detail)
        return outcome

    def verify_place(self) -> VerificationOutcome:
        """La balle est-elle dans le carré cible après retrait du bras ?"""
        time.sleep(self.settle_time_s)
        samples = self._grab_detections()

        inside = sum(1 for _, det in samples if det.found and self._in_target_polygon(det))
        outside = sum(1 for _, det in samples if det.found and not self._in_target_polygon(det))
        missing = sum(1 for _, det in samples if not det.found)
        n = len(samples)

        debug = self.detector.draw_debug(samples[-1][0], samples[-1][1])
        cv2.polylines(debug, [self.polygon.astype(np.int32)], True, (255, 128, 0), 2)
        self._save_debug(debug, "place_check")

        if inside / n >= self.min_agreement:
            outcome = VerificationOutcome(
                VerificationStatus.VERIFIED, f"Balle dans le carré sur {inside}/{n} frames.",
                samples[-1][1], n,
            )
        elif outside / n >= self.min_agreement:
            outcome = VerificationOutcome(
                VerificationStatus.FAILED, f"Balle hors du carré sur {outside}/{n} frames.",
                samples[-1][1], n,
            )
        elif missing / n >= self.min_agreement:
            # Balle absente = elle est peut-être encore dans la pince, ou cachée.
            outcome = VerificationOutcome(
                VerificationStatus.UNCERTAIN,
                f"Balle non détectée sur {missing}/{n} frames: dépôt non confirmé "
                "(balle encore en pince, hors champ, ou occultée).",
                samples[-1][1], n,
            )
        else:
            outcome = VerificationOutcome(
                VerificationStatus.UNCERTAIN,
                f"Frames contradictoires (dedans={inside}, dehors={outside}, absente={missing}, n={n}).",
                samples[-1][1], n,
            )

        log.info("Vérification dépôt: %s — %s", outcome.status.value, outcome.detail)
        log_event("verify_place", status=outcome.status.value, detail=outcome.detail)
        return outcome


class WristCameraVerifier(VerifierInterface):
    """V2 — vérification par caméra poignet.

    Point d'extension déclaré pour que la machine à états n'ait rien à changer:
    il suffira d'injecter cette classe à la place d'OverheadVerifier, ou de
    combiner les deux (voir CompositeVerifier).
    """

    def __init__(self, camera: CameraSource, detector: BallDetector) -> None:
        self.camera = camera
        self.detector = detector

    def verify_grasp(self, source_uv_px):  # pragma: no cover - V2
        raise NotImplementedError(
            "Caméra poignet prévue en V2: nécessite sa propre calibration et ses "
            "propres seuils HSV (l'éclairage y est très différent du zénithal)."
        )

    def verify_place(self):  # pragma: no cover - V2
        raise NotImplementedError("Caméra poignet prévue en V2")


class CompositeVerifier(VerifierInterface):
    """Combine plusieurs vérificateurs: le premier VERIFIED/FAILED l'emporte."""

    def __init__(self, verifiers: Sequence[VerifierInterface]) -> None:
        if not verifiers:
            raise ValueError("CompositeVerifier nécessite au moins un vérificateur")
        self.verifiers = list(verifiers)

    def _run(self, method: str, *args) -> VerificationOutcome:
        last = VerificationOutcome(VerificationStatus.UNCERTAIN, "aucun vérificateur concluant")
        for verifier in self.verifiers:
            outcome = getattr(verifier, method)(*args)
            if outcome.status is not VerificationStatus.UNCERTAIN:
                return outcome
            last = outcome
        return last

    def verify_grasp(self, source_uv_px):
        return self._run("verify_grasp", source_uv_px)

    def verify_place(self):
        return self._run("verify_place")
