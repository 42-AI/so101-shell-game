import html
import io
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from streamlit.runtime.scriptrunner import get_script_run_ctx

load_dotenv()

from agent.graph import graph  # noqa: E402
from robot.tools import SIMULATION  # noqa: E402

START_MESSAGE = "I'm done shuffling the cups, find the ball!"
VIDEOS_DIR = Path(__file__).resolve().parent.parent
VIDEO = VIDEOS_DIR / "luigi.mp4"

st.set_page_config(
    page_title="Where's the ball?", layout="wide"
)

st.markdown(
    """
<style>
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
    max-width: 100% !important;
}
[data-testid="stColumn"]:first-child {
    position: sticky;
    top: 1rem;
    align-self: flex-start;
}
[data-testid="stColumn"]:first-child video {
    height: calc(100vh - 2rem);
    width: 100%;
    object-fit: cover;
    border-radius: 14px;
}
.magnus-board {
    height: 55vh;
    background: #1b1424;
    border: 3px solid #e8b931;
    border-radius: 14px;
    padding: 12px 22px 16px;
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
    color: #25862f;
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
            f'<div class="{kind}">{html.escape(text)}</div>'
            for kind, text in self.entries
        )
        self.panel.markdown(board_html(body), unsafe_allow_html=True)


def board_html(body: str) -> str:
    return (
        '<div class="magnus-board">'
        '<div class="title">Magnus live</div>'
        f'<div class="scroll"><div>{body}</div></div>'
        "</div>"
    )


def start_game() -> None:
    st.session_state.run_game = True


def show_button(slot, disabled: bool) -> None:
    slot.button(
        "Let's go!",
        type="primary",
        width="stretch",
        on_click=start_game,
        disabled=disabled,
        key="go_busy" if disabled else "go",
    )


left, right = st.columns(2, gap="medium")

with left:
    st.video(str(VIDEO), autoplay=True, loop=True, muted=True)

with right:
    playing = bool(st.session_state.get("run_game"))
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
    button_slot = st.empty()
    show_button(button_slot, disabled=playing)
    board_panel = st.empty()
    board_panel.markdown(
        board_html(
            '<div class="idle">'
            "Step right up, step right up! Magnus awaits a challenger..."
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def play(board: LiveBoard) -> None:
    """Run one game through the agent graph, showing each step live."""
    verdict = None
    for update in graph.stream(
        {"messages": [HumanMessage(START_MESSAGE)]},
        stream_mode="updates",
    ):
        board.render()
        for node, out in update.items():
            if node == "assistant":
                message = out["messages"][-1]
                if message.content:
                    board.add("magnus", message.content)
            elif node == "finish":
                if out.get("cups_comment"):
                    board.add("magnus", out["cups_comment"])
                verdict = out.get("verdict")
                if verdict:
                    board.add("verdict", verdict)
    if verdict is None:
        board.add(
            "log", "I did not lift any cup. Play again and show the ball."
        )


if playing:
    st.session_state.run_game = False
    with right:
        board = LiveBoard(board_panel, sys.stdout)
        board.render()
        real_stdout = sys.stdout
        sys.stdout = board
        try:
            play(board)
        finally:
            sys.stdout = real_stdout
            board.render()
            show_button(button_slot, disabled=False)
