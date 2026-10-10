"""Détection d'une balle colorée unique par seuillage HSV + contours.

Choix assumés:
  - HSV et jamais BGR direct: la teinte est bien plus stable que le triplet RGB
    quand l'éclairage de la pièce change.
  - Rouge = deux intervalles (autour de H=0 et H=179 en convention OpenCV).
  - Ouverture (retire le bruit sel) PUIS fermeture (rebouche la balle).
  - Le meilleur candidat est choisi par score, jamais le premier contour trouvé.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .logger import get_logger
from .types import BallDetection, StableDetection

log = get_logger("detector")


@dataclass
class HsvRange:
    """Un intervalle HSV inclusif, en convention OpenCV (H:0-179, S/V:0-255)."""

    h_min: int
    h_max: int
    s_min: int
    s_max: int
    v_min: int
    v_max: int

    @property
    def lower(self) -> np.ndarray:
        return np.array([self.h_min, self.s_min, self.v_min], dtype=np.uint8)

    @property
    def upper(self) -> np.ndarray:
        return np.array([self.h_max, self.s_max, self.v_max], dtype=np.uint8)

    @classmethod
    def from_list(cls, values: Sequence[int]) -> "HsvRange":
        if len(values) != 6:
            raise ValueError(f"Intervalle HSV attendu [h_min,h_max,s_min,s_max,v_min,v_max], reçu {values!r}")
        return cls(*[int(v) for v in values])


@dataclass
class DetectorConfig:
    """Paramètres de détection. Tous exposés dans vision.yaml."""

    hsv_ranges: List[HsvRange]
    blur_ksize: int = 5
    open_ksize: int = 5
    close_ksize: int = 9
    open_iterations: int = 1
    close_iterations: int = 2
    min_area_px: float = 150.0
    max_area_px: float = 60000.0
    min_radius_px: float = 6.0
    max_radius_px: float = 120.0
    min_circularity: float = 0.70
    border_margin_px: int = 5
    roi: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) en pixels

    @classmethod
    def from_config(cls, cfg: dict) -> "DetectorConfig":
        """Construit depuis la section `detector:` de vision.yaml."""
        ranges = [HsvRange.from_list(r) for r in cfg["hsv_ranges"]]
        if not ranges:
            raise ValueError("detector.hsv_ranges est vide")
        roi = cfg.get("roi")
        return cls(
            hsv_ranges=ranges,
            blur_ksize=cfg.get("blur_ksize", 5),
            open_ksize=cfg.get("open_ksize", 5),
            close_ksize=cfg.get("close_ksize", 9),
            open_iterations=cfg.get("open_iterations", 1),
            close_iterations=cfg.get("close_iterations", 2),
            min_area_px=cfg.get("min_area_px", 150.0),
            max_area_px=cfg.get("max_area_px", 60000.0),
            min_radius_px=cfg.get("min_radius_px", 6.0),
            max_radius_px=cfg.get("max_radius_px", 120.0),
            min_circularity=cfg.get("min_circularity", 0.70),
            border_margin_px=cfg.get("border_margin_px", 5),
            roi=tuple(roi) if roi else None,
        )


def _odd(k: int) -> int:
    """Un noyau morphologique/gaussien doit être impair et >= 1."""
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def circularity(area_px: float, perimeter_px: float) -> float:
    """4*pi*A/P^2. Vaut 1.0 pour un disque parfait, moins sinon."""
    if perimeter_px <= 1e-9:
        return 0.0
    return float(4.0 * math.pi * area_px / (perimeter_px * perimeter_px))


class BallDetector:
    """Détecteur d'une balle unique de couleur connue."""

    def __init__(self, config: DetectorConfig) -> None:
        self.cfg = config
        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (_odd(config.open_ksize),) * 2
        )
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (_odd(config.close_ksize),) * 2
        )

    # ---------------------------------------------------------------- masque

    def build_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Masque binaire de la couleur cible, nettoyé morphologiquement."""
        img = frame_bgr
        if self.cfg.blur_ksize > 1:
            k = _odd(self.cfg.blur_ksize)
            img = cv2.GaussianBlur(img, (k, k), 0)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # Union des intervalles: indispensable pour le rouge, qui est à cheval
        # sur la discontinuité H=0/H=179.
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for rng in self.cfg.hsv_ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, rng.lower, rng.upper))

        if self.cfg.roi is not None:
            x, y, w, h = self.cfg.roi
            roi_mask = np.zeros_like(mask)
            roi_mask[max(0, y):y + h, max(0, x):x + w] = 255
            mask = cv2.bitwise_and(mask, roi_mask)

        # Ouverture d'abord: on efface le bruit avant de le figer par fermeture.
        if self.cfg.open_iterations > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, self._open_kernel, iterations=self.cfg.open_iterations
            )
        if self.cfg.close_iterations > 0:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, self._close_kernel, iterations=self.cfg.close_iterations
            )
        return mask

    # ------------------------------------------------------------- détection

    def detect(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> BallDetection:
        """Détecte au plus une balle. Ne lève jamais: retourne found=False."""
        ts = time.time() if timestamp is None else timestamp
        if frame_bgr is None or frame_bgr.size == 0:
            return BallDetection(found=False, timestamp=ts, reason="EMPTY_FRAME")

        height, width = frame_bgr.shape[:2]
        mask = self.build_mask(frame_bgr)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return BallDetection(found=False, timestamp=ts, debug_mask=mask, reason="NO_CONTOUR")

        best: Optional[BallDetection] = None
        best_score = -1.0
        rejected: List[str] = []

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not (self.cfg.min_area_px <= area <= self.cfg.max_area_px):
                rejected.append(f"area={area:.0f}")
                continue

            perimeter = float(cv2.arcLength(contour, True))
            circ = circularity(area, perimeter)
            if circ < self.cfg.min_circularity:
                rejected.append(f"circ={circ:.2f}")
                continue

            (u, v), radius = cv2.minEnclosingCircle(contour)
            if not (self.cfg.min_radius_px <= radius <= self.cfg.max_radius_px):
                rejected.append(f"radius={radius:.1f}")
                continue

            m = self.cfg.border_margin_px
            if m > 0 and not (m <= u <= width - m and m <= v <= height - m):
                # Une balle coupée par le bord donne un centre biaisé.
                rejected.append("border")
                continue

            # Centroïde (moments) plus précis que le centre du cercle englobant.
            moments = cv2.moments(contour)
            if moments["m00"] > 1e-9:
                u = moments["m10"] / moments["m00"]
                v = moments["m01"] / moments["m00"]

            # Score: la circularité prime (forme), l'aire départage les ex aequo.
            fill_ratio = area / (math.pi * radius * radius) if radius > 0 else 0.0
            score = circ * 0.6 + fill_ratio * 0.3 + min(area / self.cfg.max_area_px, 1.0) * 0.1

            if score > best_score:
                best_score = score
                best = BallDetection(
                    found=True,
                    u_px=float(u),
                    v_px=float(v),
                    radius_px=float(radius),
                    area_px=area,
                    circularity=circ,
                    timestamp=ts,
                    debug_mask=mask,
                    reason="OK",
                )

        if best is None:
            reason = "ALL_CANDIDATES_REJECTED"
            log.debug("%s (%d contours): %s", reason, len(contours), ", ".join(rejected[:8]))
            return BallDetection(found=False, timestamp=ts, debug_mask=mask, reason=reason)

        return best

    # ---------------------------------------------------------------- rendu

    def draw_debug(self, frame_bgr: np.ndarray, det: BallDetection) -> np.ndarray:
        """Superpose la détection et son statut sur une copie de la frame."""
        canvas = frame_bgr.copy()

        if self.cfg.roi is not None:
            x, y, w, h = self.cfg.roi
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (200, 200, 0), 1)

        if det.found:
            center = (int(round(det.u_px)), int(round(det.v_px)))
            cv2.circle(canvas, center, int(round(det.radius_px)), (0, 255, 0), 2)
            cv2.drawMarker(canvas, center, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            lines = [
                "STATUS: FOUND",
                f"u,v = {det.u_px:.1f}, {det.v_px:.1f} px",
                f"r = {det.radius_px:.1f} px   area = {det.area_px:.0f} px2",
                f"circularity = {det.circularity:.3f}",
            ]
            color = (0, 255, 0)
        else:
            lines = ["STATUS: NOT FOUND", f"reason = {det.reason}"]
            color = (0, 0, 255)

        for i, line in enumerate(lines):
            y = 24 + 22 * i
            cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        return canvas


class TemporalStabilizer:
    """Fenêtre glissante des N dernières détections + filtrage robuste.

    On accepte une cible seulement si la balle est vue sur assez de frames ET
    que la dispersion XY reste sous seuil: ça élimine les faux positifs
    clignotants et les reflets, avant tout mouvement du robot.
    """

    def __init__(
        self,
        window: int = 7,
        min_valid: int = 5,
        max_std_px: float = 3.0,
        use_median: bool = True,
    ) -> None:
        if min_valid > window:
            raise ValueError("stabilizer.min_valid ne peut pas dépasser stabilizer.window")
        self.window = int(window)
        self.min_valid = int(min_valid)
        self.max_std_px = float(max_std_px)
        self.use_median = bool(use_median)
        self._buf: Deque[BallDetection] = deque(maxlen=self.window)

    @classmethod
    def from_config(cls, cfg: dict) -> "TemporalStabilizer":
        """Construit depuis la section `stabilizer:` de vision.yaml."""
        return cls(
            window=cfg.get("window", 7),
            min_valid=cfg.get("min_valid", 5),
            max_std_px=cfg.get("max_std_px", 3.0),
            use_median=cfg.get("use_median", True),
        )

    def reset(self) -> None:
        self._buf.clear()

    def push(self, det: BallDetection) -> None:
        self._buf.append(det)

    def result(self) -> StableDetection:
        """Agrège la fenêtre courante."""
        valid = [d for d in self._buf if d.found]
        n = len(valid)
        if n < self.min_valid:
            return StableDetection(
                ok=False,
                n_samples=n,
                reason=f"NOT_ENOUGH_DETECTIONS ({n}/{self.min_valid})",
            )

        us = np.array([d.u_px for d in valid], dtype=float)
        vs = np.array([d.v_px for d in valid], dtype=float)
        rs = np.array([d.radius_px for d in valid], dtype=float)

        std_u, std_v = float(np.std(us)), float(np.std(vs))
        if std_u > self.max_std_px or std_v > self.max_std_px:
            return StableDetection(
                ok=False,
                u_px=float(np.median(us)),
                v_px=float(np.median(vs)),
                radius_px=float(np.median(rs)),
                std_u_px=std_u,
                std_v_px=std_v,
                n_samples=n,
                reason=f"UNSTABLE (std=({std_u:.2f},{std_v:.2f}) > {self.max_std_px:.2f} px)",
            )

        agg = np.median if self.use_median else np.mean
        return StableDetection(
            ok=True,
            u_px=float(agg(us)),
            v_px=float(agg(vs)),
            radius_px=float(agg(rs)),
            std_u_px=std_u,
            std_v_px=std_v,
            n_samples=n,
            reason="OK",
        )
