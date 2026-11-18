"""Where the repo keeps its videos, models and recordings.

A bare file name (as written in .env, e.g. SIM_SHUFFLE_VIDEO=whichCup.mp4)
is looked up in its folder; any other path is taken relative to the repo
root, so it works whatever the current directory is.
"""

from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_DIR / "assets"
VIDEOS_DIR = ASSETS_DIR / "videos"
MODELS_DIR = REPO_DIR / "models"
RECORDINGS_DIR = REPO_DIR / "recordings"


def _resolve(name: str, folder: Path) -> str:
    path = Path(name).expanduser()
    if path.is_absolute():
        return str(path)
    if len(path.parts) == 1:
        return str(folder / path)
    return str(REPO_DIR / path)


def video_path(name: str) -> str:
    return _resolve(name, VIDEOS_DIR)


def model_path(name: str) -> str:
    return _resolve(name, MODELS_DIR)


def asset_path(name: str) -> str:
    return _resolve(name, ASSETS_DIR)
