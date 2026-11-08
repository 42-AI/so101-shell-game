"""Shell-game agent: the robot finds the ball, lifts the cup, and copes.

    perceive -> assistant --pick_and_place--> robot -> verify -> assistant
                    |    \\--give_up---------> robot -> finish
                    \\--(no tool)----------------------> finish -> END

perceive  watches the shuffle until the cups stay still 3 s: which cup hides
          the ball, which cup it may have been swapped with, shuffle stats.
assistant Qwen, a cocky fairground robot: lifts a cup, then after each
          result decides to retry, try the other cup, or give up.
verify    what the lift showed: ball found / cup lifted, no ball / cup
          not moved (the arm missed). Sent back to Qwen.
finish    final verdict: won if the ball was ever found.

Simulation (SIMULATION=1, the only mode for now):
    perceive  reads SIM_SHUFFLE_VIDEO at 20 fps
    robot     pick_and_place does not move the arm, it reports success
    verify    reads SIM_RESULT_VIDEO at 20 fps; a comma-separated list
              gives one video per attempt (the last one repeats)
"""

import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from robot.tools import SIMULATION, pick_and_place
from vision.shell_game import (
    OUTCOME_SENTENCES,
    SHUFFLE_DONE_AFTER_S,
    analyze_result_video,
    ball_position_sentence,
    watch_shuffle,
)
from vision.vision_service import ObjectTracker, make_tracker
from config_argparse import args

load_dotenv()

SIM_SHUFFLE_VIDEO = os.environ.get("SIM_SHUFFLE_VIDEO", "whichCup.mp4")
SIM_RESULT_VIDEOS = [
    v.strip()
    for v in os.environ.get("SIM_RESULT_VIDEO", "result.mp4").split(",")
    if v.strip()
]
MAX_ATTEMPTS = 3

WIN = "J'ai gagné ! 🎉"
LOSE = "J'ai perdu... 😢"


@tool
def give_up(reason: str) -> str:
    """Give up this game and admit defeat.

    Call it when the ball was not found and trying again is pointless
    (no other plausible cup, or the arm keeps failing).

    Args:
        reason: one short sentence explaining why you give up.
    """
    return "Game over: you gave up."


tools = [pick_and_place, give_up]
llm = ChatGroq(model="qwen/qwen3.8-27b")
llm_with_tools = llm.bind_tools(tools, parallel_tool_calls=False)

SYSTEM_PROMPT = f"""You are Magnus, a robot arm (SO-101) running a \
fairground shell game. The player hid a ball under one of three cups and \
shuffled them. You must find the ball by lifting a cup.

Personality: a cocky, playful fairground showman. Tease the player \
gently (never mean), brag when you win, be a funny bad loser when you \
lose. Comment on the shuffle using the vision stats (fast or slow, many \
crossings or none). Speak French, use "tu", no pet names (the player can \
be anyone). Every message is one or two short sentences.

Tools:
- pick_and_place(task): lift a cup. task is "left_cup", "middle_cup" or \
"right_cup" (camera point of view).
- give_up(reason): admit defeat and end the game.
Call at most one tool per message. You have {MAX_ATTEMPTS} lifts per game.

How to play:
1. The vision system reports where the ball is, possibly a second cup it \
hesitated with, and shuffle stats. Lift the reported cup with \
pick_and_place, with one teasing sentence. If the ball could not be \
located, call give_up.
2. After each lift you get the result:
   - "ball found": you won. Celebrate, call no tool.
   - "cup not moved": the arm missed. Lift the same cup again.
   - "cup lifted, no ball": the vision was wrong. If it hesitated with \
another cup you have not lifted yet, lift that one. If two cups were \
already lifted with no ball, the ball must be under the third: lift it. \
Otherwise call give_up.
3. Never lift a cup again after it was lifted with no ball under it.
4. When no lifts are left, call no tool: concede in one funny sentence.
"""


class AgentState(MessagesState):
    # Vision result of the shuffle: "left_cup" / ... or None.
    ball_cup: Optional[str]
    # Cup the vision hesitated with, or None.
    alternative_cup: Optional[str]
    # How the end of the shuffle was detected, for the UI.
    shuffle_end: Optional[str]
    # Lifts done so far, and the outcome of the last one.
    attempts: int
    outcome: Optional[str]
    won: bool
    # Final verdict: WIN or LOSE.
    verdict: Optional[str]


@lru_cache
def tracker() -> ObjectTracker:
    return make_tracker(cpu=args.cpu)


def perceive(state: AgentState) -> dict:
    fresh = {"attempts": 0, "outcome": None, "won": False, "verdict": None}
    if not SIMULATION:
        # Live shuffle tracking (camera + VisionService) comes next.
        message = SystemMessage("Vision: live tracking is not available yet.")
        return {
            **fresh,
            "ball_cup": None,
            "alternative_cup": None,
            "shuffle_end": None,
            "messages": [message],
        }
    print(f"[vision] watching the shuffle in {SIM_SHUFFLE_VIDEO} ...")
    shuffle = watch_shuffle(SIM_SHUFFLE_VIDEO, tracker())
    if shuffle.stopped_moving:
        how = (
            f"gobelets immobiles depuis {SHUFFLE_DONE_AFTER_S:g} s, "
            f"à {shuffle.finished_at:.1f} s"
        )
    else:
        how = f"fin de la vidéo à {shuffle.finished_at:.1f} s"
    shuffle_end = f"T'as fini de mélanger ! ({how})"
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


def assistant(state: AgentState) -> dict:
    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]
    if state.get("won") or state.get("attempts", 0) >= MAX_ATTEMPTS:
        # Game decided: Qwen only reacts, it cannot lift anything else.
        response = llm.invoke(messages)
    else:
        response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def after_assistant(state: AgentState) -> str:
    last = state["messages"][-1]
    return "robot" if getattr(last, "tool_calls", None) else "finish"


def after_robot(state: AgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and last.name == "give_up":
        return "finish"
    return "verify"


def last_lifted_cup(state: AgentState) -> Optional[str]:
    for message in reversed(state["messages"]):
        for call in getattr(message, "tool_calls", None) or []:
            if call["name"] == "pick_and_place":
                return call["args"].get("task")
    return None


def verify(state: AgentState) -> dict:
    """What did the lift show? Reported to Qwen, who decides what next."""
    attempts = state.get("attempts", 0) + 1
    cup = last_lifted_cup(state)
    if not SIMULATION:
        message = SystemMessage(
            "Result: live verification is not available yet. Call no tool."
        )
        return {"attempts": MAX_ATTEMPTS, "messages": [message]}

    video = SIM_RESULT_VIDEOS[min(attempts, len(SIM_RESULT_VIDEOS)) - 1]
    print(f"[vision] attempt {attempts}: analyzing result video {video} ...")
    outcome = analyze_result_video(video, tracker())
    print(f"[vision] {OUTCOME_SENTENCES[outcome]}")

    readable = {
        "ball_found": "ball found",
        "lifted_no_ball": "cup lifted, no ball",
        "not_lifted": "cup not moved",
    }[outcome]
    left = MAX_ATTEMPTS - attempts
    content = (
        f'Result of lift {attempts} ("{cup}"): {readable}. '
        f"{left} lift(s) left."
    )
    return {
        "attempts": attempts,
        "outcome": outcome,
        "won": state.get("won", False) or outcome == "ball_found",
        "messages": [SystemMessage(content)],
    }


def finish(state: AgentState) -> dict:
    verdict = WIN if state.get("won") else LOSE
    print(f"[game] {verdict}")
    return {"verdict": verdict, "messages": [AIMessage(verdict)]}


builder = StateGraph(AgentState)
builder.add_node("perceive", perceive)
builder.add_node("assistant", assistant)
builder.add_node("robot", ToolNode(tools))
builder.add_node("verify", verify)
builder.add_node("finish", finish)

builder.add_edge(START, "perceive")
builder.add_edge("perceive", "assistant")
builder.add_conditional_edges(
    "assistant", after_assistant, {"robot": "robot", "finish": "finish"}
)
builder.add_conditional_edges(
    "robot", after_robot, {"verify": "verify", "finish": "finish"}
)
builder.add_edge("verify", "assistant")
builder.add_edge("finish", END)

graph = builder.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    path = "agent/robot_agent.png"
    graph.get_graph().draw_mermaid_png(output_file_path=path)
