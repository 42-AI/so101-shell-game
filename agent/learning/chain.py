from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import MessagesState, StateGraph, START, END

load_dotenv()

llm = ChatGroq(model="qwen/qwen3.6-27b")

def multiply(a: int, b: int) -> int:
    """Multiply a and b.

    Args:
        a: first int
        b: second int
    """
    return a * b

llm_with_tools = llm.bind_tools([multiply])

class MessagesState(MessagesState):
    pass

def tool_calling_llm(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("tool_calling_llm", tool_calling_llm)
builder.add_edge(START, "tool_calling_llm")
builder.add_edge("tool_calling_llm", END)
graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path="agent/learning/chain.png")

if __name__ == "__main__":
    for query in ["Hello!", "Multiply 2 and 3"]:
        result = graph.invoke({"messages": HumanMessage(content=query)})
        for m in result["messages"]:
            m.pretty_print()
