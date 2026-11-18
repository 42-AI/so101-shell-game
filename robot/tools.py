import json
import os
import shutil
import subprocess
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from langchain_core.tools import tool

load_dotenv()

SIMULATION = os.environ.get("SIMULATION", "0") == "1"

# The arm is driven by RobotOneShot.py: one attempt, then the arm goes
# back to its start pose and the script exits. It needs lerobot, so it runs
# with the lerobot env's Python: LEROBOT_PYTHON, or else the Python next to
# LEROBOT_ROLLOUT.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOT_ONE_SHOT = os.path.join(REPO_DIR, "robot", "RobotOneShot.py")
LEROBOT_PYTHON = os.path.expanduser(os.environ.get("LEROBOT_PYTHON", ""))
LEROBOT_ROLLOUT = os.environ.get("LEROBOT_ROLLOUT", "lerobot-rollout")
ROBOT_PORT = os.environ.get(
    "ROBOT_PORT",
    "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00",
)
ROBOT_ID = os.environ.get("ROBOT_ID", "magnus_follower")
ROBOT_CAMERAS = os.environ.get(
    "ROBOT_CAMERAS",
    "{front: {type: opencv, index_or_path: "
    "/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, "
    "width: 640, height: 480, fps: 30}, "
    "iphone: {type: opencv, index_or_path: /dev/video6, "
    "width: 640, height: 480, fps: 30}}",
)
# Longest an attempt may last. It usually ends earlier: RobotOneShot.py
# stops once the gripper has closed on the cup and opened again.
ROLLOUT_DURATION_S = int(os.environ.get("ROLLOUT_DURATION_S", "30"))

SMOLVLA_POLICY_PATH = os.environ.get(
    "SMOLVLA_POLICY_PATH", "rbalazs/smolvla_demomodel"
)
N_ACTION_STEPS = os.environ.get("ROLLOUT_N_ACTION_STEPS", "")

# Tool task -> RobotOneShot.py --cup value.
CUPS = {
    "left_cup": "left",
    "middle_cup": "middle",
    "right_cup": "right",
}

# RobotOneShot.py exit code when --max_time is reached.
EXIT_TIMEOUT = 2

PREPROCESSOR_FILE = "policy_preprocessor.json"


def lerobot_python() -> str | None:
    if LEROBOT_PYTHON:
        return LEROBOT_PYTHON
    rollout = shutil.which(LEROBOT_ROLLOUT)
    if rollout is None:
        return None
    python = os.path.join(os.path.dirname(rollout), "python")
    return python if os.path.isfile(python) else None


@lru_cache
def policy_rename_map(policy_path: str) -> dict[str, str]:
    local = os.path.join(os.path.expanduser(policy_path), PREPROCESSOR_FILE)
    path = (
        local
        if os.path.isfile(local)
        else hf_hub_download(policy_path, PREPROCESSOR_FILE)
    )
    with open(path) as f:
        steps = json.load(f)["steps"]
    for step in steps:
        if step.get("registry_name") == "rename_observations_processor":
            return step["config"]["rename_map"]
    return {}


@tool
def pick_and_place(
    task: Literal["left_cup", "middle_cup", "right_cup"],
) -> str:
    """Run the trained policy on the robot arm to perform a manipulation task.

    Args:
        task: "left_cup" to pick up the cup on the left and put it down,
            "middle_cup" to pick up the cup in the middle and put it down,
            "right_cup" to pick up the cup on the right and put it down.
    """
    if SIMULATION:
        print(f"[robot] SIMULATION: pick_and_place({task!r}) not executed")
        return f"{task} done."
    python = lerobot_python()
    if python is None:
        return (
            f"{LEROBOT_ROLLOUT} not found: activate the lerobot env "
            "or set LEROBOT_PYTHON."
        )
    try:
        rename_map = policy_rename_map(SMOLVLA_POLICY_PATH)
    except Exception as e:
        return f"Could not load policy {SMOLVLA_POLICY_PATH}: {e}"

    cmd = [
        python,
        ROBOT_ONE_SHOT,
        f"--cup={CUPS[task]}",
        f"--max_time={ROLLOUT_DURATION_S}",
        f"--policy.path={SMOLVLA_POLICY_PATH}",
        f"--robot.port={ROBOT_PORT}",
        f"--robot.id={ROBOT_ID}",
        f"--robot.cameras={ROBOT_CAMERAS}",
        "--display_data=false",
        # Always passed, even empty: otherwise RobotOneShot.py adds its own.
        f"--rename_map={json.dumps(rename_map)}",
    ]
    if N_ACTION_STEPS:
        cmd.append(f"--policy.n_action_steps={N_ACTION_STEPS}")
    print(f"[robot] pick_and_place({task!r}): {' '.join(cmd)}")
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=ROLLOUT_DURATION_S + 120,
        )
    except FileNotFoundError:
        return f"{python} not found: set LEROBOT_PYTHON in .env."
    except subprocess.TimeoutExpired:
        return f"{task} timed out."
    if res.returncode == EXIT_TIMEOUT:
        return (
            f"{task}: time limit ({ROLLOUT_DURATION_S} s) reached before the "
            "cup was put down, the arm went back to its start pose."
        )
    if res.returncode != 0:
        print(
            f"[robot] {task} failed (exit {res.returncode}):\n"
            f"{res.stderr[-800:]}"
        )
        return f"{task} failed: {res.stderr[-800:]}"
    return f"{task} done."
