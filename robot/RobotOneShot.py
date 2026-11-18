"""Run the demo model once: one pick-and-place attempt, then exit.

The model never learned to stop: once the cup is put down it starts the
task again. This script watches the gripper and ends the run when the
attempt is over:

    open (approach)  ->  closed (cup grasped)  ->  open again (cup put down)

--after seconds after the gripper opens again, the policy stops, the arm
glides back to its start pose and the script exits.

If that never happens, the run stops after --max_time seconds. A cup still
in the gripper is let go in place before the arm goes back.

Thresholds come from the training demos and the rollouts of
smolvla_demotrim: gripper about 2 closed and empty, 18-24 holding a cup,
40-45 open. In the demos, the operator ended the episode about 1 s after
the gripper opened again.

Run in the lerobot env, with the arm in its rest pose (it is the pose the
robot returns to at the end):

    conda activate lerobot
    python robot/RobotOneShot.py --cup=left
    python robot/RobotOneShot.py --cup=right --after=1.5 --max_time=40

Any lerobot-rollout flag overrides the defaults below, e.g.
--display_data=false to run without the Rerun viewer.

Exit code: 0 attempt over, 2 time limit reached, 1 error or interrupted.
"""

import sys
import time

from lerobot.configs import parser
from lerobot.rollout import (
    LinkedEvent,
    RolloutConfig,
    build_rollout_context,
    create_strategy,
)
from lerobot.rollout.controller import RolloutController, RolloutEvent

# Importing the rollout script registers the robot and camera config types.
from lerobot.scripts import lerobot_rollout  # noqa: F401
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.process import ProcessSignalHandler
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import (
    init_visualization,
    shutdown_visualization,
)

POSITIONS = ["left", "middle", "right"]
DEFAULT_CUP = "middle"

# Longest a run may last, and the time between the gripper opening again
# and the end of the run (seconds). Set with --max_time / --after.
MAX_TIME_S = 30.0
AFTER_S = 1.0

GRIPPER_KEY = "gripper.pos"

# Gripper values (0-100): about 2 closed and empty, 18-24 holding a cup,
# 40-45 open.
OPEN_ABOVE = 30.0  # the gripper counts as open above this
CLOSED_BELOW = 26.0  # and as closed (on the cup or empty) below this
HOLD_S = 0.2  # how long a state must last to count (filters jitter)

# Used by safe_return: below GRIPPER_CLOSED the gripper is empty and
# closed, so the arm can go back as is.
GRIPPER_CLOSED = 8.0
GRIPPER_OPEN = 45.0

EXIT_CODES = {"done": 0, "timeout": 2}

DEFAULT_ARGS = [
    "--strategy.type=base",
    "--policy.path=/home/rbalazs/outputs/train/smolvla_demotrim_aug/checkpoints/last/pretrained_model",
    "--robot.type=so101_follower",
    "--robot.port=/dev/ttyACM0",
    "--robot.id=magnus_follower",
    "--robot.cameras={front: {type: opencv, index_or_path: "
    "/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, "
    "width: 640, height: 480, fps: 30}, iphone: {type: opencv, "
    "index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}",
    '--rename_map={"observation.images.front": "observation.images.camera1", '
    '"observation.images.iphone": "observation.images.camera2"}',
    "--display_data=false",
]


def task_for(position: str) -> str:
    return f"Pick up the {position} cup and put it down"


def with_defaults(user_args: list[str]) -> list[str]:
    # lerobot reads the first occurrence of a flag, so only add the
    # defaults the user did not pass.
    user_flags = {arg.split("=", 1)[0] for arg in user_args}
    defaults = [a for a in DEFAULT_ARGS if a.split("=", 1)[0] not in user_flags]
    return defaults + user_args


def pop_flag(args: list[str], name: str, default, cast=float):
    """Take --name=value out of args (lerobot doesn't know our own flags)."""
    value, rest = default, []
    for arg in args:
        if arg.startswith(f"--{name}="):
            value = cast(arg.split("=", 1)[1])
        else:
            rest.append(arg)
    return value, rest


def glide(robot, target: dict[str, float], seconds: float, fps: int = 50) -> None:
    """Move the joints in target smoothly from where they are now."""
    obs = robot.get_observation()
    start = {k: obs[k] for k in target}
    steps = max(int(seconds * fps), 1)
    for step in range(1, steps + 1):
        t = step / steps
        robot.send_action({k: start[k] + (target[k] - start[k]) * t for k in target})
        precise_sleep(1 / fps)


def safe_return(hw) -> bool:
    """Go back to the start pose without crushing a cup in the gripper.

    Replaces the strategy's return move. When the gripper is not closed, it
    opens in place first, the arm goes home with it open, then it closes.
    """
    home = hw.initial_position
    robot = hw.robot_wrapper
    try:
        obs = robot.get_observation()
        if obs[GRIPPER_KEY] >= GRIPPER_CLOSED:
            here = {k: obs[k] for k in home}
            opened = max(obs[GRIPPER_KEY], GRIPPER_OPEN)
            glide(robot, {**here, GRIPPER_KEY: opened}, 0.7)
            glide(robot, {**home, GRIPPER_KEY: opened}, 3.0)
        glide(robot, home, 0.7)
    except Exception as e:
        print(f"\n!!! Retour en position initiale impossible : {e}\n")
        return False
    return True


class AttemptWatcher:
    """Follows the gripper during the run and stops it once the attempt is over."""

    # What the gripper must do next, in order.
    STEPS = ["open", "closed", "open"]

    def __init__(self, task: str, max_time: float, after: float) -> None:
        self.task = task
        self.max_time = max_time
        self.after = after
        self.controller: RolloutController | None = None
        self.start: float | None = None  # when the run started
        self.step = 0
        self.since: float | None = None
        self.reopened_at: float | None = None
        self.result: str | None = None  # "done", "timeout", "error", "interrupted"

    def update(self, obs: dict) -> None:
        """Called on every control step with the latest motor positions."""
        if self.start is None or self.result is not None:
            return
        now = time.perf_counter()

        if now - self.start >= self.max_time:
            self.finish("timeout", f"Temps max ({self.max_time:.0f} s) atteint")
            return

        if self.reopened_at is not None:
            if now - self.reopened_at >= self.after:
                self.finish("done", "Attempt over")
            return

        grip = obs[GRIPPER_KEY]
        wanted = self.STEPS[self.step]
        if (grip > OPEN_ABOVE) if wanted == "open" else (grip < CLOSED_BELOW):
            self.since = now if self.since is None else self.since
            if now - self.since >= HOLD_S:
                self.step += 1
                self.since = None
                if self.step == len(self.STEPS):
                    self.reopened_at = now
                    print(
                        f"\n=== Gripper closed then opened again ({now - self.start:.1f} s), "
                        f"stopping in {self.after:.1f} s\n",
                        flush=True,
                    )
        else:
            self.since = None

    def finish(self, result: str, message: str) -> None:
        self.result = result
        print(f"\n=== {message}, retour en position initiale\n", flush=True)
        # Only sets flags: safe to call from the control thread.
        self.controller.stop()

    def on_event(self, event: RolloutEvent, _payload=None) -> None:
        if event is RolloutEvent.SEGMENT_STARTED:
            self.start = time.perf_counter()
            print(f"\n=== Essai : {self.task}\n", flush=True)
        elif event in (RolloutEvent.ENGINE_FAILED, RolloutEvent.STRATEGY_FAILED):
            self.result = "error"
            print(f"\n!!! Error, stopping:\n{self.controller.failure_traceback}\n")


@parser.wrap()
def run(cfg: RolloutConfig) -> str | None:
    init_logging()
    if cfg.display_data:
        init_visualization(
            cfg.display_mode,
            session_name="RobotOneShot",
            ip=cfg.display_ip,
            port=cfg.display_port,
        )

    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown_event = LinkedEvent(signal_handler.shutdown_event)
    ctx = build_rollout_context(cfg, shutdown_event)
    strategy = create_strategy(cfg.strategy)

    watcher = AttemptWatcher(cfg.task, MAX_TIME_S, AFTER_S)

    # Show every motor reading to the watcher.
    robot = ctx.hardware.robot_wrapper
    read_observation = robot.get_observation

    def get_observation():
        obs = read_observation()
        watcher.update(obs)
        return obs

    robot.get_observation = get_observation
    strategy.return_to_initial_position = safe_return

    try:
        strategy.setup(ctx)
        watcher.controller = RolloutController(strategy, ctx, on_event=watcher.on_event)
        watcher.controller.start()
        watcher.controller.serve()
    except KeyboardInterrupt:
        pass
    finally:
        if watcher.result is None:
            watcher.result = "interrupted"
            print("\n=== Stop requested, going back to the start pose\n", flush=True)
        # Glides home with safe_return, then disconnects the robot.
        strategy.teardown(ctx)
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)
    return watcher.result


if __name__ == "__main__":
    args = sys.argv[1:]
    MAX_TIME_S, args = pop_flag(args, "max_time", MAX_TIME_S)
    AFTER_S, args = pop_flag(args, "after", AFTER_S)
    cup, args = pop_flag(args, "cup", DEFAULT_CUP, cast=str)
    if cup not in POSITIONS:
        sys.exit(f"--cup must be one of {', '.join(POSITIONS)} (got: {cup})")
    if not any(arg.startswith("--task=") for arg in args):
        args.append(f"--task={task_for(cup)}")
    # The run length is handled by AttemptWatcher, so lerobot runs without
    # a time limit.
    sys.argv = [sys.argv[0], *with_defaults(args), "--duration=0"]
    register_third_party_plugins()
    result = run()
    print(f"\nResult: {result}")
    sys.exit(EXIT_CODES.get(result, 1))
