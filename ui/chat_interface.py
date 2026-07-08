# curl https://url/v1/models

import streamlit as st
import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.link_button("Check the code here", "https://github.com/42-AI/robotical")
st.image("assets/assistant.png", width=100)
st.title("Hi ! What do you want me to do ?")

client = Groq(api_key=os.environ["GROQ_API_KEY"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "..", "assets")

AVATARS = {
    "assistant": os.path.join(ASSETS_DIR, "assistant.png"),
    "user": "🧑",
}

if "model" not in st.session_state:
    st.session_state["model"] = "qwen/qwen3.6-27b"

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])

# audio_value = st.audio_input("Record a voice message")

def stream_groq_response(stream):
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            yield content

if prompt := st.chat_input("What is up?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        stream = client.chat.completions.create(
            model=st.session_state["model"],
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ],
            stream=True,
            reasoning_effort="none",
        )
        response = st.write_stream(stream_groq_response(stream))
    st.session_state.messages.append({"role": "assistant", "content": response})
