"""Test the demo model: the robot repeats the selected cup task forever.

Each run lasts --duration seconds, then the arm goes back to its start pose
and the task starts again. Model and robot stay loaded between runs.

A run is never cut while the gripper is open or holding the cup: the model
gets up to --extra_time more seconds to put the cup down and close the
gripper. If it still hasn't, the gripper opens in place to let go of the cup
before the arm goes back, so the cup is not crushed or carried away.

Keys:  ← / →  select the left / middle / right cup (applied right away)
       q      stop (Ctrl-C works too)

Run in the lerobot env, with the arm in its rest pose (it is the pose the
robot returns to between runs):

    conda activate lerobot
    python testRobot.py
    python testRobot.py --duration=30 --extra_time=15 --policy.path=rbalazs/smolvla_demomodel

Any lerobot-rollout flag overrides the defaults below, e.g.
--display_data=false to run without the Rerun viewer.
"""

import os
import select
import sys
import termios
import threading
import time
import tty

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
START_POSITION = "middle"

# Length of a run, and how long a run may go on past it while the gripper
# is still busy with the cup (seconds). Set with --duration / --extra_time.
DURATION_S = 20.0
EXTRA_TIME_S = 15.0

# Gripper values (0-100) seen in the training data: about 1.7 closed at rest,
# 17-26 holding a cup, 40-50 open. Below GRIPPER_CLOSED the gripper is empty
# and closed, so the arm can go back safely.
GRIPPER_KEY = "gripper.pos"
GRIPPER_CLOSED = 8.0
GRIPPER_OPEN = 45.0

DEFAULT_ARGS = [
    "--strategy.type=base",
    "--policy.path=outputs/train/smolvla_demomodel/checkpoints/last/pretrained_model",
    "--robot.type=so101_follower",
    "--robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B7B016645-if00",
    "--robot.id=magnus_follower",
    "--robot.cameras={front: {type: opencv, index_or_path: /dev/video4, " #dev/video20 ou dev/video21
    "width: 640, height: 480, fps: 30}, iphone: {type: opencv, "
    "index_or_path: /dev/video6, width: 640, height: 480, fps: 30}}",
    '--rename_map={"observation.images.front": "observation.images.camera1", '
    '"observation.images.iphone": "observation.images.camera2"}',
    f"--task=Pick up the {START_POSITION} cup and put it down",
    "--display_data=true",
]

KEY_LEFT = b"\x1b[D"
KEY_RIGHT = b"\x1b[C"


def task_for(position: str) -> str:
    return f"Pick up the {position} cup and put it down"


def with_defaults(user_args: list[str]) -> list[str]:
    # lerobot reads the first occurrence of a flag, so only add the
    # defaults the user did not pass.
    user_flags = {arg.split("=", 1)[0] for arg in user_args}
    defaults = [a for a in DEFAULT_ARGS if a.split("=", 1)[0] not in user_flags]
    return defaults + user_args


def pop_flag(args: list[str], name: str, default: float) -> tuple[float, list[str]]:
    """Take --name=value out of args (lerobot doesn't know our own flags)."""
    value, rest = default, []
    for arg in args:
        if arg.startswith(f"--{name}="):
            value = float(arg.split("=", 1)[1])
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


class TaskLoop:
    def __init__(self, duration: float, extra_time: float) -> None:
        self.index = POSITIONS.index(START_POSITION)
        self.run_count = 0
        self.controller: RolloutController | None = None
        self.duration = duration
        self.extra_time = extra_time
        # Set by the control thread: when the current run started, and the
        # last gripper position read from the robot.
        self.run_start: float | None = None
        self.gripper: float | None = None
        self.extended = False

    @property
    def task(self) -> str:
        return task_for(POSITIONS[self.index])

    def show_selection(self) -> None:
        labels = [
            f"[{p.upper()}]" if i == self.index else p
            for i, p in enumerate(POSITIONS)
        ]
        print(f"\n>>> Tasse choisie :  ◀  {'  '.join(labels)}  ▶\n", flush=True)

    def move(self, step: int) -> None:
        index = min(max(self.index + step, 0), len(POSITIONS) - 1)
        if index == self.index:
            return
        self.index = index
        self.show_selection()
        self.controller.set_task(self.task)

    def on_event(self, event: RolloutEvent, _payload=None) -> None:
        # Runs on the control thread; the controller calls below only set
        # flags, they don't block.
        controller = self.controller
        if event is RolloutEvent.SEGMENT_STARTED:
            self.run_count += 1
            self.extended = False
            self.run_start = time.perf_counter()
            print(f"\n=== Essai {self.run_count} : {self.task}\n", flush=True)
        elif event in (RolloutEvent.RESET_DONE, RolloutEvent.RESET_SKIPPED):
            # reset() restores the launch task: apply the current choice.
            controller.set_task(self.task)
            controller.start()
        elif event is RolloutEvent.RESET_FAILED:
            print("\n!!! Le retour en position initiale a échoué, arrêt.\n")
            controller.stop()
        elif event in (RolloutEvent.ENGINE_FAILED, RolloutEvent.STRATEGY_FAILED):
            print(f"\n!!! Erreur, arrêt :\n{controller.failure_traceback}\n")

    def end_run(self, message: str) -> None:
        self.run_start = None
        print(f"\n=== {message}, retour en position initiale\n", flush=True)
        self.controller.reset()

    def watch_time(self) -> None:
        """End each run after --duration, but not in the middle of a grasp."""
        while not self.controller.stopped:
            time.sleep(0.1)
            start = self.run_start
            if start is None:
                continue
            elapsed = time.perf_counter() - start
            if elapsed < self.duration:
                continue
            if self.gripper is not None and self.gripper < GRIPPER_CLOSED:
                self.end_run("Fin de l'essai")
            elif elapsed >= self.duration + self.extra_time:
                self.end_run("Temps supplémentaire écoulé, la pince lâche le gobelet")
            elif not self.extended:
                self.extended = True
                print(
                    f"\n=== Temps écoulé mais la pince est occupée : on laisse "
                    f"finir (max {self.extra_time:.0f} s)\n",
                    flush=True,
                )

    def read_keys(self) -> None:
        fd = sys.stdin.fileno()
        while not self.controller.stopped:
            ready, _, _ = select.select([fd], [], [], 0.2)
            if not ready:
                continue
            key = os.read(fd, 3)
            if key == KEY_LEFT:
                self.move(-1)
            elif key == KEY_RIGHT:
                self.move(+1)
            elif key in (b"q", b"Q"):
                print("\n=== Arrêt demandé\n", flush=True)
                self.controller.stop()
                return


@parser.wrap()
def run(cfg: RolloutConfig) -> None:
    init_logging()
    if cfg.display_data:
        init_visualization(
            cfg.display_mode,
            session_name="testRobot",
            ip=cfg.display_ip,
            port=cfg.display_port,
        )

    signal_handler = ProcessSignalHandler(use_threads=True, display_pid=False)
    shutdown_event = LinkedEvent(signal_handler.shutdown_event)
    ctx = build_rollout_context(cfg, shutdown_event)
    strategy = create_strategy(cfg.strategy)

    loop = TaskLoop(DURATION_S, EXTRA_TIME_S)

    # Keep the last gripper position, read on every control step.
    robot = ctx.hardware.robot_wrapper
    read_observation = robot.get_observation

    def get_observation():
        obs = read_observation()
        loop.gripper = obs.get(GRIPPER_KEY)
        return obs

    robot.get_observation = get_observation
    strategy.return_to_initial_position = safe_return

    fd = sys.stdin.fileno()
    terminal = termios.tcgetattr(fd)
    try:
        strategy.setup(ctx)
        loop.controller = RolloutController(strategy, ctx, on_event=loop.on_event)
        loop.controller.set_task(loop.task)
        loop.controller.start()

        print("\n←/→ : choisir la tasse   q : arrêter")
        loop.show_selection()

        # Keys arrive one by one, without Enter; Ctrl-C still works.
        tty.setcbreak(fd)
        threading.Thread(target=loop.read_keys, daemon=True).start()
        threading.Thread(target=loop.watch_time, daemon=True).start()
        loop.controller.serve()
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, terminal)
        strategy.teardown(ctx)
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)
    print(f"\n{loop.run_count} essai(s) lancé(s).")


if __name__ == "__main__":
    args = sys.argv[1:]
    DURATION_S, args = pop_flag(args, "duration", DURATION_S)
    EXTRA_TIME_S, args = pop_flag(args, "extra_time", EXTRA_TIME_S)
    # The run length is handled by TaskLoop.watch_time, so lerobot runs
    # without a time limit.
    sys.argv = [sys.argv[0], *with_defaults(args), "--duration=0"]
    register_third_party_plugins()
    run()
