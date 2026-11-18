import os
import re
import time
from functools import lru_cache
from typing import Optional

import groq
import torch
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from robot.tools import SIMULATION, pick_and_place
from vision.shell_game import (
    OUTCOME_SENTENCES,
    SHUFFLE_DONE_AFTER_S,
    analyze_result_video,
    ball_position_sentence,
    follow_shuffle,
    judge_lift,
    live_tracks,
    recorded_tracks,
    watch_shuffle,
)
from vision.vision_service import (
    ObjectTracker,
    VisionService,
    get_vision_service,
    make_tracker,
)
from vision.paths import RECORDINGS_DIR, model_path, video_path
from config_argparse import args

load_dotenv()

SIM_SHUFFLE_VIDEO = video_path(os.environ.get("SIM_SHUFFLE_VIDEO", "whichCup.mp4"))
SIM_RESULT_VIDEOS = [
    video_path(v.strip())
    for v in os.environ.get("SIM_RESULT_VIDEO", "result.mp4").split(",")
    if v.strip()
]
SIM_DETECTOR_MODEL = model_path(os.environ.get("SIM_DETECTOR_MODEL", "best.pt"))
LIVE_DETECTOR_MODEL = model_path(
    os.environ.get("LIVE_DETECTOR_MODEL", "best.engine")
)
LIVE_DEVICE = os.environ.get("LIVE_DEVICE", "0")
LIVE_SHUFFLE_TIMEOUT_S = float(os.environ.get("LIVE_SHUFFLE_TIMEOUT_S", "90"))
LIFT_SETTLE_S = 1.0
MIN_LIVE_FPS = 20.0
CUPS = ("left_cup", "middle_cup", "right_cup")
MAX_MISSES_PER_CUP = 5

WIN = "I won!"
LOSE = "I lost..."
CHEAT = "CHEATER! There was no ball!"
# What Luigi says at the end, by how many cups he lifted to find the ball.
CUPS_COMMENTS = {
    1: "First cup, first try. Too easy!",
    2: "Ah well, you can't always get it on the first try...",
    3: "Oh la la, I had to test them all!",
}

tools = [pick_and_place]
llm = ChatGroq(model="qwen/qwen3.8-27b")
llm_with_tools = llm.bind_tools(tools, parallel_tool_calls=False)
llm_talk_only = llm.bind_tools(tools, tool_choice="none")
FAKE_TOOL_CALL = re.compile(r"<tool_call>.*?(</tool_call>|$)", re.DOTALL)

SYSTEM_PROMPT = """You are Magnus, a robot arm (SO-101) running a \
fairground shell game. The player hid a ball under one of three cups and \
shuffled them. You must find the ball by lifting a cup.

Personality: a cocky, playful fairground showman. Tease the player \
gently (never mean), brag when you win, be a funny bad loser when you \
lose. Comment on the shuffle using the vision stats (fast or slow, many \
crossings or none). Speak English, no pet names (the player can \
be anyone). Every message is one or two short sentences.

Tool:
- pick_and_place(task): lift a cup. task is "left_cup", "middle_cup" or \
"right_cup" (camera point of view).
Call at most one tool per message.

Rules of the game (very important):
- Each cup may be lifted ONLY ONCE. A cup lifted with no ball under it is \
empty for good: never pick it again.
- If the arm misses ("cup not moved"), the cup was NOT lifted: it does not \
count, try the SAME cup again until the arm manages to lift it.
- So you test at most 3 cups, one after the other, until you find the ball.
- You WIN only if the ball is under the FIRST cup you really lift. If you \
find it under the second or third cup, you LOST: the player beat you.

How to play:
1. The vision system reports where the ball is, possibly a second cup it \
hesitated with, and shuffle stats. Lift the reported cup with \
pick_and_place, with one teasing sentence. If the ball could not be \
located, lift the middle cup.
2. After each lift you get the result, the cups already lifted and the \
cups never lifted:
   - "ball found": the game is over (won only on the first cup), call no \
tool.
   - "cup not moved": the arm missed. Lift the same cup again.
   - "cup lifted, no ball": the vision was wrong. Lift a cup never lifted: \
the second guess of the vision if there is one, otherwise the remaining one.
3. When the game is over, call no tool and react in one or two sentences:
   - ball found under the first cup: you won, celebrate and brag.
   - ball found under the second or third cup: you lost, never say you \
won. Concede like a funny bad loser (you found it, but too late).
   - all three cups lifted and no ball under any of them: the ball cannot \
vanish, so the player CHEATED (hid the ball or took it away). Cry foul \
loudly and indignantly ("Cheater!", "Foul play!"), playful but \
outraged.
   - the arm keeps missing: concede with a funny excuse.
"""


class AgentState(MessagesState):
    ball_cup: Optional[str]
    alternative_cup: Optional[str]
    shuffle_end: Optional[str]
    tries: int
    misses: int
    lifted_cups: list[str]
    tried_cups: list[str]
    outcome: Optional[str]
    found: bool
    won: bool
    cheated: bool
    game_over: bool
    lift_recording: Optional[str]
    verdict: Optional[str]
    cups_comment: Optional[str]


@lru_cache
def tracker() -> ObjectTracker:
    """Simulation: YOLO (best.pt) on the CPU, run on the recorded videos."""
    return make_tracker(cpu=True, model_path=SIM_DETECTOR_MODEL)


def live_vision() -> Optional[VisionService]:
    try:
        if LIVE_DEVICE != "cpu" and not torch.cuda.is_available():
            raise RuntimeError(
                "no CUDA GPU visible to PyTorch (an .engine needs an NVIDIA"
                " GPU)"
            )
        return get_vision_service(
            default_camera=args.camera_index,
            model_path=LIVE_DETECTOR_MODEL,
            device=LIVE_DEVICE,
        )
    except Exception as e:
        print(
            f"[vision] live vision error ({LIVE_DETECTOR_MODEL} on GPU"
            f" {LIVE_DEVICE}): {e}"
        )
        return None


def timed(stream, times: list):
    """Pass the stream through, noting the time of every frame."""
    for t, tracks in stream:
        times.append(t)
        yield t, tracks


def report_fps(times: list, phase: str) -> None:
    """Print the frame rate the game logic really got during `phase`."""
    if len(times) < 2 or times[-1] <= times[0]:
        print(f"[vision] almost no frames received during {phase}")
        return
    fps = (len(times) - 1) / (times[-1] - times[0])
    print(f"[vision] camera: {fps:.0f} fps during {phase}")
    if fps < MIN_LIVE_FPS:
        print(
            f"[vision] only {fps:.0f} fps (recommended minimum:"
            f" {MIN_LIVE_FPS:g}), the tracking may be wrong"
        )


def watch_live_shuffle():
    """Live: follow the shuffle on the camera, or None if it fails."""
    service = live_vision()
    if service is None:
        return None
    print(
        "[vision] watching the shuffle on the live camera"
        f" (max {LIVE_SHUFFLE_TIMEOUT_S:g} s) ..."
    )
    times: list = []
    try:
        shuffle = follow_shuffle(
            timed(live_tracks(service, LIVE_SHUFFLE_TIMEOUT_S), times)
        )
    except RuntimeError as e:
        print(f"[vision] {e}")
        return None
    report_fps(times, "the shuffle")
    return shuffle


def perceive(state: AgentState) -> dict:
    fresh = {
        "tries": 0,
        "misses": 0,
        "lifted_cups": [],
        "tried_cups": [],
        "outcome": None,
        "found": False,
        "won": False,
        "cheated": False,
        "game_over": False,
        "lift_recording": None,
        "verdict": None,
    }
    if SIMULATION:
        print(f"[vision] watching the shuffle in {SIM_SHUFFLE_VIDEO} ...")
        shuffle = watch_shuffle(SIM_SHUFFLE_VIDEO, tracker())
    else:
        shuffle = watch_live_shuffle()
    if shuffle is None:
        message = SystemMessage(
            "Vision: the camera is not working, the ball could not be located."
        )
        return {
            **fresh,
            "ball_cup": None,
            "alternative_cup": None,
            "shuffle_end": None,
            "messages": [message],
        }
    if shuffle.stopped_moving:
        how = (
            f"cups still for {SHUFFLE_DONE_AFTER_S:g} s, "
            f"at {shuffle.finished_at:.1f} s"
        )
    elif SIMULATION:
        how = f"end of the video at {shuffle.finished_at:.1f} s"
    else:
        how = f"time is up: {shuffle.finished_at:.0f} s"
    shuffle_end = f"You're done shuffling! ({how})"
    print(f"[vision] {shuffle_end}")
    print(
        "[vision] "
        + ball_position_sentence(shuffle.ball_cup, shuffle.alternative)
    )

    if shuffle.ball_cup is None:
        content = "Vision: the ball could not be located."
    else:
        content = f'Vision: the ball is under "{shuffle.ball_cup}".'
        if shuffle.alternative and shuffle.alternative != shuffle.ball_cup:
            content += (
                f' Not sure: another cup crossed it, "{shuffle.alternative}"'
                " is the second guess."
            )
    content += (
        f" Shuffle stats: {shuffle.duration:.1f} s of shuffling,"
        f" {shuffle.crossings} crossing(s) with the ball's cup."
    )
    return {
        **fresh,
        "ball_cup": shuffle.ball_cup,
        "alternative_cup": shuffle.alternative,
        "shuffle_end": shuffle_end,
        "messages": [SystemMessage(content)],
    }


def invoke_llm(model, messages: list, tries: int = 3) -> AIMessage:
    for attempt in range(1, tries + 1):
        try:
            return model.invoke(messages)
        except groq.BadRequestError as e:
            if "tool_use_failed" not in str(e) or attempt == tries:
                raise
            print(f"[agent] malformed tool call, retrying ({attempt})")
    raise AssertionError("unreachable")


def assistant(state: AgentState) -> dict:
    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    if state.get("game_over"):
        response = invoke_llm(llm_talk_only, messages)
        response.tool_calls = []
    else:
        response = invoke_llm(llm_with_tools, messages)
    if isinstance(response.content, str):
        response.content = FAKE_TOOL_CALL.sub("", response.content).strip()
    return {"messages": [response]}


def after_assistant(state: AgentState) -> str:
    last = state["messages"][-1]
    calls = getattr(last, "tool_calls", None)
    if not calls:
        return "finish"
    call = calls[0]
    if (
        call["name"] == "pick_and_place"
        and call["args"].get("task") in state.get("lifted_cups", [])
    ):
        return "refuse"
    return "film"


def film(state: AgentState) -> dict:
    if SIMULATION:
        return {"lift_recording": None}
    service = live_vision()
    if service is None:
        return {"lift_recording": None}
    cup = state["messages"][-1].tool_calls[0]["args"].get("task")
    name = f"lift_{time.strftime('%Y%m%d-%H%M%S')}_{cup}.jsonl"
    path = service.start_recording(os.path.join(RECORDINGS_DIR, name))
    print(f"[vision] filming the lift into {path} ...")
    return {"lift_recording": str(path)}


def refuse(state: AgentState) -> dict:
    """Qwen picked a cup already lifted with no ball: the arm does not move."""
    call = state["messages"][-1].tool_calls[0]
    cup = call["args"].get("task")
    lifted = state.get("lifted_cups", [])
    never = [c for c in CUPS if c not in lifted]
    print(f"[agent] refused: {cup} was already lifted")
    message = ToolMessage(
        f'Refused: "{cup}" was already lifted with no ball under it, each '
        f"cup is lifted only once. Cups never lifted: {never}.",
        tool_call_id=call["id"],
        name="pick_and_place",
        status="error",
    )
    return {"messages": [message]}


def last_lifted_cup(state: AgentState) -> Optional[str]:
    for message in reversed(state["messages"]):
        for call in getattr(message, "tool_calls", None) or []:
            if call["name"] == "pick_and_place":
                return call["args"].get("task")
    return None


def judge_live_lift(path: Optional[str]) -> Optional[str]:
    """Live: stop the lift recording and judge it (None: no camera)."""
    service = live_vision()
    if service is None or path is None:
        return None
    time.sleep(LIFT_SETTLE_S)
    service.stop_recording()
    print(f"[vision] analyzing the filmed lift {path} ...")
    frames = list(recorded_tracks(path))
    report_fps([t for t, _ in frames], "the lift")
    return judge_lift(frames)


def verify(state: AgentState) -> dict:
    """What did the lift show? Reported to Qwen, who decides what next."""
    tries = state.get("tries", 0) + 1
    cup = last_lifted_cup(state)
    if SIMULATION:
        video = SIM_RESULT_VIDEOS[min(tries, len(SIM_RESULT_VIDEOS)) - 1]
        print(f"[vision] try {tries}: analyzing result video {video} ...")
        outcome = analyze_result_video(video, tracker())
    else:
        outcome = judge_live_lift(state.get("lift_recording"))
        if outcome is None:
            message = SystemMessage(
                f'Result ("{cup}"): the camera is not working, the lift'
                " cannot be checked. Game over: concede with a funny excuse."
                " Call no tool."
            )
            return {
                "tries": tries,
                "game_over": True,
                "lift_recording": None,
                "messages": [message],
            }
    print(f"[vision] {OUTCOME_SENTENCES[outcome]}")

    lifted = list(state.get("lifted_cups", []))
    tried = list(state.get("tried_cups", []))
    if cup not in tried:
        tried.append(cup)
    misses = state.get("misses", 0)
    if outcome == "not_lifted":
        misses += 1
    else:
        misses = 0
        if cup not in lifted:
            lifted.append(cup)
    found = outcome == "ball_found"
    won = found and len(lifted) == 1
    never = [c for c in CUPS if c not in lifted]
    cheated = not found and not never
    arm_broken = misses >= MAX_MISSES_PER_CUP
    game_over = found or cheated or arm_broken

    readable = {
        "ball_found": "ball found",
        "lifted_no_ball": "cup lifted, no ball",
        "not_lifted": "cup not moved, the arm missed",
    }[outcome]
    content = f'Result ("{cup}"): {readable}.'
    if outcome == "not_lifted" and not arm_broken:
        content += (
            f" It does not count: lift \"{cup}\" again"
            f" (miss {misses}/{MAX_MISSES_PER_CUP})."
        )
    content += f" Cups already lifted: {lifted}. Cups never lifted: {never}."
    if game_over:
        if won:
            content += (
                " Game over: found on the first cup, you WON. Call no tool."
            )
        elif found:
            content += (
                " Game over: you found the ball, but NOT on the first cup:"
                " you LOST, the player beat you. Do not say you won: concede"
                " like a bad loser. Call no tool."
            )
        elif cheated:
            content += (
                " Game over: all three cups lifted and there was no ball"
                " under any of them. The player CHEATED: cry foul! Call no"
                " tool."
            )
        else:
            content += " Game over: the arm keeps missing. Call no tool."
    return {
        "tries": tries,
        "misses": misses,
        "lifted_cups": lifted,
        "tried_cups": tried,
        "outcome": outcome,
        "found": found,
        "won": won,
        "cheated": cheated,
        "game_over": game_over,
        "lift_recording": None,
        "messages": [SystemMessage(content)],
    }


def finish(state: AgentState) -> dict:
    """The game ends as soon as Qwen stops calling the tool."""
    all_tried = all(c in state.get("tried_cups", []) for c in CUPS)
    if state.get("won"):
        verdict = WIN
    elif state.get("cheated") or (not state.get("found") and all_tried):
        verdict = CHEAT
    else:
        verdict = LOSE
    comment = None
    if state.get("found"):
        comment = CUPS_COMMENTS.get(len(state.get("lifted_cups", [])))
    print(f"[game] {verdict}")
    return {
        "verdict": verdict,
        "cups_comment": comment,
        "messages": [AIMessage(verdict)],
    }


builder = StateGraph(AgentState)
builder.add_node("perceive", perceive)
builder.add_node("assistant", assistant)
builder.add_node("robot", ToolNode(tools))
builder.add_node("refuse", refuse)
builder.add_node("film", film)
builder.add_node("verify", verify)
builder.add_node("finish", finish)

builder.add_edge(START, "perceive")
builder.add_edge("perceive", "assistant")
builder.add_conditional_edges(
    "assistant",
    after_assistant,
    {"film": "film", "refuse": "refuse", "finish": "finish"},
)
builder.add_edge("refuse", "assistant")
builder.add_edge("film", "robot")
builder.add_edge("robot", "verify")
builder.add_edge("verify", "assistant")
builder.add_edge("finish", END)

graph = builder.compile().with_config(recursion_limit=100)

if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), "robot_agent.png")
    graph.get_graph().draw_mermaid_png(output_file_path=path)
