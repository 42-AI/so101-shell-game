# curl https://url/v1/models

from openai import OpenAI
import streamlit as st
import os

st.link_button("Check the code here", "https://github.com/42-AI/robotical")
st.image("assets/assistant.png", width=100)
st.title("Hi ! What do you want me to do ?")

client = OpenAI(
    api_key="not-needed",
    base_url="https://url/v1"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "..", "assets")

AVATARS = {
    "assistant": os.path.join(ASSETS_DIR, "assistant.png"),
    "user": "🧑",
}

if "openai_model" not in st.session_state:
    st.session_state["openai_model"] = "qwen"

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
        stream = client.chat.completions.create(
            model=st.session_state["openai_model"],
            messages=[
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ],
            stream=True,
        )
        response = st.write_stream(stream)
    st.session_state.messages.append({"role": "assistant", "content": response})
