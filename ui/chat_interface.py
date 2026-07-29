import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent.graph import graph

load_dotenv()

st.link_button("Check the code here", "https://github.com/42-AI/robotical")
st.image("assets/assistant.png", width=100)
st.title("Hi ! What do you want me to do ?")
st.button("STOP", icon="🚨", type="primary")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "..", "assets")

AVATARS = {
    "assistant": os.path.join(ASSETS_DIR, "assistant.png"),
    "user": "🧑",
}

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])

# audio_value = st.audio_input("Record a voice message")

if prompt := st.chat_input("What is up?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Thinking..."):
            id = st.session_state.thread_id
            config = {"configurable": {"thread_id": id}}
            result = graph.invoke(
                {"messages": [HumanMessage(content=prompt)]}, config
            )
        response = result["messages"][-1].content
        st.markdown(response)
    message = {"role": "assistant", "content": response}
    st.session_state.messages.append(message)
