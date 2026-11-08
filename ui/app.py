"""Shell game UI: one button starts a game, the agent does the rest.

    uv run streamlit run ui/app.py --server.headless true
"""

import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

load_dotenv()

from agent.graph import WIN, graph  # noqa: E402  (needs the .env loaded)
from robot.tools import SIMULATION  # noqa: E402
from vision.shell_game import (  # noqa: E402
    CUP_NAMES,
    OUTCOME_SENTENCES,
    ball_position_sentence,
)

START_MESSAGE = "J'ai fini de mélanger les gobelets, trouve la balle !"

st.set_page_config(page_title="Où est la balle ?", page_icon="🎯")

st.image("assets/assistant.png", width=100)
st.title("Où est la balle ?")
st.write(
    "Place la balle sous un gobelet, appuie sur **C'est parti !** puis "
    "mélange. Quand tu t'arrêtes 3 secondes, je trouve la balle."
)
if SIMULATION:
    st.caption("Mode simulation : vidéos enregistrées, bras immobile.")


def play() -> None:
    """Run one game through the agent graph, showing each step live."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    verdict = None
    with st.status("Mélange ! Je regarde...", expanded=True) as status:
        for update in graph.stream(
            {"messages": [HumanMessage(START_MESSAGE)]},
            config,
            stream_mode="updates",
        ):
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
                    status.update(label="Je réfléchis...")
                elif node == "assistant":
                    message = out["messages"][-1]
                    if message.content:
                        st.write("🤖 " + message.content)
                    for call in message.tool_calls:
                        if call["name"] == "pick_and_place":
                            cup = CUP_NAMES.get(call["args"].get("task"), "")
                            status.update(
                                label=f"Je soulève le verre {cup}..."
                            )
                elif node == "robot":
                    for message in out["messages"]:
                        if message.name == "give_up":
                            st.write("🏳️ J'abandonne.")
                        else:
                            st.write("🦾 Verre soulevé.")
                    status.update(label="Je regarde s'il y a la balle...")
                elif node == "verify":
                    if out.get("outcome"):
                        st.write(OUTCOME_SENTENCES[out["outcome"]])
                    status.update(label="Je réfléchis...")
                elif node == "finish":
                    verdict = out.get("verdict")
        status.update(label="Partie terminée", state="complete")

    if verdict is None:
        st.warning("Je n'ai soulevé aucun verre. Rejoue en montrant la balle.")
    elif verdict == WIN:
        st.success(f"## {verdict}")
        st.balloons()
    else:
        st.error(f"## {verdict}")


def start_game() -> None:
    st.session_state.run_game = True


if st.session_state.get("run_game"):
    # One game per click: the flag is cleared before playing, so the
    # rerun triggered by "Rejouer" starts a fresh game.
    st.session_state.run_game = False
    play()
    st.button(
        "Rejouer",
        icon="🔁",
        type="primary",
        width="stretch",
        on_click=start_game,
    )
else:
    st.button(
        "C'est parti !",
        icon="🎲",
        type="primary",
        width="stretch",
        on_click=start_game,
    )
