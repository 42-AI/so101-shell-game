import os
import subprocess
from typing import Literal

from langchain_core.tools import tool

LEROBOT_ROLLOUT = os.environ.get("LEROBOT_ROLLOUT", "lerobot-rollout")
ROBOT_PORT = os.environ.get("ROBOT_PORT", "/dev/ttyACM0")
ROBOT_ID = os.environ.get("ROBOT_ID", "Magnus")
ROBOT_CAMERAS = os.environ.get(
    "ROBOT_CAMERAS",
    "{front: {type: opencv, index_or_path: 6, "
    "width: 640, height: 480, fps: 30}, "
    "iphone: {type: opencv, index_or_path: 7, "
    "width: 640, height: 480, fps: 30}}",
)
ROLLOUT_DURATION_S = int(os.environ.get("ROLLOUT_DURATION_S", "60"))

TRAIN_DIR = os.path.expanduser("~/.cache/huggingface/lerobot/outputs/train")
CKPT = "run/checkpoints/last/pretrained_model"

# Each task maps to its own trained policy: ACT ignores --task,
# so changing the prompt alone does not change the motion.
TASKS = {
    "left_cup": {
        "policy": os.environ.get(
            "LEFT_CUP_POLICY_PATH",
            f"{TRAIN_DIR}/act_rbalazs_DamogranLeftCup_all_"
            f"2026-09-22_10-40-30/{CKPT}",
        ),
        "prompt": "Pick up the left cup and put it down",
    },
    "middle_cup": {
        "policy": os.environ.get("MIDDLE_CUP_POLICY_PATH", ""),
        "prompt": "Pick up the middle cup and put it down",
    },
    "right_cup": {
        "policy": os.environ.get("RIGHT_CUP_POLICY_PATH", ""),
        "prompt": "Pick up the right cup and put it down",
    },
}


@tool
def pick_and_place(
    task: Literal["left_cup", "middle_cup", "right_cup"],
) -> str:
    """Run a trained policy on the robot arm to perform a manipulation task.

    Args:
        task: "left_cup" to pick up the cup on the left and put it down,
            "middle_cup" to pick up the cup in the middle and put it down,
            "right_cup" to pick up the cup on the right and put it down.
    """
    cfg = TASKS[task]
    if not cfg["policy"]:
        return f"No trained policy is configured for {task} yet."

    cmd = [
        LEROBOT_ROLLOUT,
        "--strategy.type=base",
        f"--policy.path={cfg['policy']}",
        "--robot.type=so101_follower",
        f"--robot.port={ROBOT_PORT}",
        f"--robot.id={ROBOT_ID}",
        f"--robot.cameras={ROBOT_CAMERAS}",
        f"--task={cfg['prompt']}",
        f"--duration={ROLLOUT_DURATION_S}",
    ]
    print(f"[robot] pick_and_place({task!r}): {' '.join(cmd)}")
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=ROLLOUT_DURATION_S + 60,
        )
    except FileNotFoundError:
        return f"{LEROBOT_ROLLOUT} not found: activate the lerobot env."
    except subprocess.TimeoutExpired:
        return f"{task} timed out."
    if res.returncode != 0:
        return f"{task} failed: {res.stderr[-800:]}"
    return f"{task} done."
