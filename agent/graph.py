import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from robot.tools import pick_and_place
from vision.camera import OpenCVCamera, StaticImageCamera
from vision.detector import Detector
from config_argparse import args

load_dotenv()

camera_image_path = os.environ.get("CAMERA_IMAGE_PATH")
camera = (
    StaticImageCamera(camera_image_path)
    if camera_image_path
    else OpenCVCamera(camera_index=args.camera_index)
)
detector = Detector(model_path="yolo26n.pt", conf_threshold=0.5)

tools = [pick_and_place]
llm = ChatGroq(model="qwen/qwen3.6-27b")
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are a helpful assistant controlling \
an SO-100/SO-101 robotic arm that can pick up objects on a \
table and place them somewhere else. \

You are given the list of objects currently detected on the \
table (with an id, a label, a pixel position, and a detection \
confidence). Use these ids when calling the pick_and_place tool. \

Rules:
- If the user's request could match more than one detected object (e.g. two \
objects with the same label), do NOT guess. Ask a short clarifying question \
instead, using the objects' positions to help the user disambiguate (e.g. \
left vs right based on x pixel coordinate). \
- If the user asks to stop, cancel, or change the target, do not call \
the tool; acknowledge and, if they gave a new target, resolve it against \
the current scene. \
- Only call pick_and_place once the target object is unambiguous.
"""


class AgentState(MessagesState):
    scene: dict


def format_scene(scene: dict) -> str:
    objects = scene.get("objects", [])
    if not objects:
        return "No objects are currently detected on the table."
    lines = ["Objects currently detected on the table:"]
    for obj in objects:
        lines.append(
            f"- {obj['id']}: {obj['label']} at pixel {obj['center_pixel']} "
            f"(confidence {obj['confidence']})"
        )
    return "\n".join(lines)


def perceive(state: AgentState) -> dict:
    frame = camera.read()
    scene = detector.detect(frame)
    if detector.is_black_screen(frame):
        content = "the screen is black"
        message = SystemMessage(content=content)
        result = {"scene": scene.to_dict(), "messages": message}
        return result
    content = "the screen is NOT black"
    message = SystemMessage(content=content)
    return {"scene": scene.to_dict(), "messages": message}


def assistant(state: AgentState) -> dict:
    system_message = SystemMessage(
        content=SYSTEM_PROMPT + "\n\n" + format_scene(state.get("scene", {}))
    )
    response = llm_with_tools.invoke([system_message] + state["messages"])
    return {"messages": [response]}


builder = StateGraph(AgentState)
builder.add_node("perceive", perceive)
builder.add_node("assistant", assistant)
builder.add_node("robot", ToolNode(tools))

builder.add_edge(START, "perceive")
builder.add_edge("perceive", "assistant")
tools = {"tools": "robot", END: END}
builder.add_conditional_edges("assistant", tools_condition, tools)
builder.add_edge("robot", "assistant")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

if __name__ == "__main__":
    path = "agent/robot_agent.png"
    graph.get_graph().draw_mermaid_png(output_file_path=path)
