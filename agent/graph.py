import os

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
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
detector = Detector(model_path="yolo26s.pt", conf_threshold=0.5, labels={"cup"})

tools = [pick_and_place]
llm = ChatGroq(model="qwen/qwen3.8-27b")
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are a helpful assistant controlling \
an SO-100/SO-101 robotic arm that runs trained policies to manipulate \
cups on a table. \

You are given the list of objects currently detected on the \
table (with an id, a label, a pixel position, and a detection \
confidence). Use it to understand the scene. \

Available tasks for the pick_and_place tool:
- "left_cup": pick up the cup on the left and put it down.
- "middle_cup": pick up the cup in the middle and put it down.
- "right_cup": pick up the cup on the right and put it down.

Rules:
- Map the user's request to one of the tasks above (e.g. "prends la \
tasse de droite" -> "right_cup"). Left/right is from the camera's \
point of view: a smaller x pixel coordinate means more to the left, \
and the middle cup is the one between the other two. \
- If the request is ambiguous (e.g. "take the cup" while two cups are \
detected), do NOT guess. Ask a short clarifying question instead. \
- If the request matches none of the tasks, say so instead of calling \
the tool. \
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


tool_node = ToolNode(tools)


def robot(state: AgentState, config: RunnableConfig) -> dict:
    if args.shared_camera:
        # lerobot-rollout reads its own copy of the feed.
        return tool_node.invoke(state, config)
    # lerobot-rollout needs the same camera: free it while the robot runs.
    camera.release()
    try:
        return tool_node.invoke(state, config)
    finally:
        try:
            camera.open()
        except RuntimeError as e:
            # perceive() retries the reopen on its next read.
            print(f"[camera] reopen failed: {e}")


builder = StateGraph(AgentState)
builder.add_node("perceive", perceive)
builder.add_node("assistant", assistant)
builder.add_node("robot", robot)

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
