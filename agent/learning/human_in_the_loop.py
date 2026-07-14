from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import NodeInterrupt

load_dotenv()

def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

def add(a: int, b: int) -> int:
    """Adds a and b.

    Args:
        a: first int
        b: second int
    """
    return a + b

def divide(a: int, b: int) -> float:
    """Divide a and b.

    Args:
        a: first int
        b: second int
    """
    return a / b

tools = [add, multiply, divide]
llm = ChatGroq(model="qwen/qwen3.6-27b")
llm_with_tools = llm.bind_tools(tools)

sys_msg = SystemMessage(content="You are a helpful assistant tasked with performing arithmetic on a set of inputs.")

def human_feedback(state: MessagesState):
    pass

def assistant(state: MessagesState):
    return {"messages": [llm_with_tools.invoke([sys_msg] + state["messages"])]}

builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_node("human_feedback", human_feedback)

builder.add_edge(START, "human_feedback")
builder.add_edge("human_feedback", "assistant")
builder.add_conditional_edges(
    "assistant",
    tools_condition, # tools or END
)
builder.add_edge("tools", "human_feedback")

memory = MemorySaver()
graph = builder.compile(interrupt_before=["human_feedback"], checkpointer=memory)

graph.get_graph().draw_mermaid_png(output_file_path="agent/learning/human_feedback.png")

# initial_input = {"messages": HumanMessage(content="Multiply 2 and 3")}
# thread = {"configurable": {"thread_id": "1"}}
# for event in graph.stream(initial_input, thread, stream_mode="values"):
#     event['messages'][-1].pretty_print()

# state = graph.get_state(thread)
# print(state.next)

# for event in graph.stream(None, thread, stream_mode="values"):
#     event['messages'][-1].pretty_print()

initial_input = {"messages": HumanMessage(content="Multiply 2 and 3")}

thread = {"configurable": {"thread_id": "1"}}

for event in graph.stream(initial_input, thread, stream_mode="values"):
    # event['messages'][-1].pretty_print()
    pass

# user_approval = input("Do you want to call the tool? (yes/no): ")

# if user_approval.lower() == "yes":
#     # If approved, continue the graph execution
#     for event in graph.stream(None, thread, stream_mode="values"):
#         event['messages'][-1].pretty_print()
        
# else:
#     print("Operation cancelled by user.")

user_input = input("Tell me how you want to update the state: ")

# graph.update_state(
#     thread,
#     {"messages": [HumanMessage(content="No, actually multiply 3 and 3!")]},
# )

graph.update_state(thread, {"messages": user_input}, as_node="human_feedback")

new_state = graph.get_state(thread).values
for m in new_state['messages']:
    m.pretty_print()

print("------")
# bc of as_node it will go directly to next node
for event in graph.stream(None, thread, stream_mode="values"):
    event['messages'][-1].pretty_print()