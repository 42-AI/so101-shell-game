"""Chargement des YAML de configuration et construction des objets.

Point unique de lecture de la config: aucun autre module ne fait d'os.path
sur config/, ce qui rend le projet testable et déplaçable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import yaml

from .logger import get_logger

log = get_logger("config")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")


class ConfigError(RuntimeError):
    """Fichier de configuration manquant ou incohérent."""


def load_yaml(path: str) -> dict:
    """Charge un YAML et échoue clairement s'il est absent ou vide."""
    if not os.path.isfile(path):
        raise ConfigError(f"Fichier de configuration introuvable: {path}")
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: contenu YAML vide ou invalide")
    return doc


def resolve_path(path: str, base: str = PROJECT_ROOT) -> str:
    """Résout un chemin relatif à la racine du projet."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


@dataclass
class AppConfig:
    """Configuration complète du projet."""

    robot: dict
    vision: dict
    workspace: dict
    pick_place: dict
    config_dir: str

    @property
    def base_frame(self) -> str:
        return self.robot.get("base_frame", "base_link")

    @property
    def homography_npy(self) -> str:
        return resolve_path(self.pick_place["calibration"]["homography_npy"])

    @property
    def homography_yaml(self) -> str:
        return resolve_path(self.pick_place["calibration"]["homography_yaml"])

    @property
    def debug_dir(self) -> str:
        return resolve_path(self.vision.get("debug", {}).get("output_dir", "outputs/debug"))

    def check_frame_consistency(self) -> None:
        """Le frame de sortie doit être le même partout: sinon, tout est faux."""
        ws_frame = self.workspace.get("base_frame")
        if ws_frame and ws_frame != self.base_frame:
            raise ConfigError(
                f"Incohérence de frame: robot.yaml -> {self.base_frame!r} mais "
                f"workspace.yaml -> {ws_frame!r}. Les coordonnées seraient exprimées "
                "dans deux repères différents."
            )


def load_app_config(config_dir: Optional[str] = None) -> AppConfig:
    """Charge les quatre YAML et vérifie leur cohérence mutuelle."""
    directory = config_dir or DEFAULT_CONFIG_DIR
    cfg = AppConfig(
        robot=load_yaml(os.path.join(directory, "robot.yaml")),
        vision=load_yaml(os.path.join(directory, "vision.yaml")),
        workspace=load_yaml(os.path.join(directory, "workspace.yaml")),
        pick_place=load_yaml(os.path.join(directory, "pick_place.yaml")),
        config_dir=directory,
    )
    cfg.check_frame_consistency()
    log.info("Configuration chargée depuis %s (frame: %s)", directory, cfg.base_frame)
    return cfg
