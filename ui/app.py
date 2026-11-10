import html
import io
import sys

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from streamlit.runtime.scriptrunner import get_script_run_ctx

load_dotenv()

from agent.graph import WIN, graph
from robot.tools import SIMULATION
from vision.shell_game import (
    CUP_NAMES,
    OUTCOME_SENTENCES,
    ball_position_sentence,
)

START_MESSAGE = "I'm done shuffling the cups, find the ball!"

st.set_page_config(page_title="Where's the ball?", page_icon="🎯")

st.markdown(
    """
<style>
/* Leave room so the game above is never hidden behind the board. */
.block-container { padding-bottom: 52vh !important; }
.magnus-board {
    position: fixed;
    left: 0;
    right: 0;
    bottom: 0;
    height: 50vh;
    z-index: 999;
    background: #1b1424;
    border-top: 4px solid #e8b931;
    padding: 12px 28px 16px;
    color: #e9e4f0;
    display: flex;
    flex-direction: column;
}
.magnus-board .title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #e8b931;
    margin-bottom: 6px;
}
/* column-reverse keeps the scroll pinned on the newest line. */
.magnus-board .scroll {
    flex: 1;
    overflow-y: auto;
    display: flex;
    flex-direction: column-reverse;
}
.magnus-board .log {
    font-family: ui-monospace, "DejaVu Sans Mono", monospace;
    font-size: 1.15rem;
    color: #b9b0c8;
    margin: 4px 0;
    overflow-wrap: anywhere;
}
.magnus-board .magnus {
    font-size: 1.9rem;
    font-weight: 700;
    color: #ffd54a;
    margin: 14px 0;
    line-height: 1.3;
}
.magnus-board .verdict {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    text-align: center;
    margin: 22px 0 6px;
}
.magnus-board .idle {
    font-size: 1.6rem;
    color: #8a7f9c;
    text-align: center;
    margin: auto 0;
}
</style>
""",
    unsafe_allow_html=True,
)


class LiveBoard(io.TextIOBase):
    def __init__(self, panel, terminal):
        self.panel = panel
        self.terminal = terminal
        self.entries: list[tuple[str, str]] = []
        self.pending = ""

    def write(self, text: str) -> int:
        self.terminal.write(text)
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line.strip():
                self.add("log", line)
        return len(text)

    def flush(self) -> None:
        self.terminal.flush()

    def add(self, kind: str, text: str) -> None:
        self.entries.append((kind, text))
        self.render()

    def render(self) -> None:
        if get_script_run_ctx(suppress_warning=True) is None:
            return
        body = "".join(
            f'<div class="{kind}">'
            + ("🎪 " if kind == "magnus" else "")
            + html.escape(text)
            + "</div>"
            for kind, text in self.entries
        )
        self.panel.markdown(board_html(body), unsafe_allow_html=True)


def board_html(body: str) -> str:
    return (
        '<div class="magnus-board">'
        '<div class="title">🎪 Magnus live</div>'
        f'<div class="scroll"><div>{body}</div></div>'
        "</div>"
    )


board_panel = st.empty()
board_panel.markdown(
    board_html(
        '<div class="idle">'
        "Step right up, step right up! Magnus awaits a challenger..."
        "</div>"
    ),
    unsafe_allow_html=True,
)

st.image("assets/assistant.png", width=100)
st.title("Where's the ball?")
st.write(
    "Press **Let's go!**, put the ball in plain sight on the table, "
    "hide it under a cup, then shuffle. When you stop for 3 seconds, "
    "I find the ball."
)
if SIMULATION:
    st.caption("Simulation mode: recorded videos, the arm does not move.")
else:
    st.caption("Live mode: live camera, the arm really moves.")


def play(board: LiveBoard) -> None:
    """Run one game through the agent graph, showing each step live."""
    verdict = None
    cup = ""
    with st.status("Shuffle! I'm watching...", expanded=True) as status:
        for update in graph.stream(
            {"messages": [HumanMessage(START_MESSAGE)]},
            stream_mode="updates",
        ):
            board.render()
            for node, out in update.items():
                if node == "perceive":
                    if out.get("shuffle_end"):
                        st.write("✋ " + out["shuffle_end"])
                    st.write(
                        "🔍 "
                        + ball_position_sentence(
                            out.get("ball_cup"), out.get("alternative_cup")
                        )
                    )
                    status.update(label="Thinking...")
                elif node == "assistant":
                    message = out["messages"][-1]
                    if message.content:
                        st.write("🤖 " + message.content)
                        board.add("magnus", message.content)
                    for call in message.tool_calls:
                        if call["name"] == "pick_and_place":
                            cup = CUP_NAMES.get(call["args"].get("task"), "")
                            status.update(
                                label=f"Lifting the {cup} cup..."
                            )
                elif node == "robot":
                    st.write(f"🦾 The arm tries the {cup} cup...")
                    status.update(label="Looking for the ball...")
                elif node == "verify":
                    if out.get("outcome"):
                        st.write(OUTCOME_SENTENCES[out["outcome"]])
                    status.update(label="Thinking...")
                elif node == "finish":
                    verdict = out.get("verdict")
                    if verdict:
                        board.add("verdict", verdict)
        status.update(label="Game over", state="complete")

    if verdict is None:
        st.warning("I did not lift any cup. Play again and show the ball.")
    elif verdict == WIN:
        st.success(f"## {verdict}")
        st.balloons()
    else:
        st.error(f"## {verdict}")


def start_game() -> None:
    st.session_state.run_game = True


if st.session_state.get("run_game"):
    st.session_state.run_game = False
    board = LiveBoard(board_panel, sys.stdout)
    board.render()
    real_stdout = sys.stdout
    sys.stdout = board
    try:
        play(board)
    finally:
        sys.stdout = real_stdout
        board.render()

st.button(
    "Let's go!",
    icon="🎲",
    type="primary",
    width="stretch",
    on_click=start_game,
)
