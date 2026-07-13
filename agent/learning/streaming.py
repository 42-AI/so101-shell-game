import asyncio
from dotenv import load_dotenv
from pprint import pprint
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, get_buffer_string, trim_messages, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from typing_extensions import Literal
from langgraph.checkpoint.memory import MemorySaver
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0) # non-reasoning model

class State(MessagesState):
    summary: str

def call_model(state : State):
    summary = state.get("summary", "")
    if summary:
        system_message = f"Summary of conversation earlier: {summary}"
        messages = [SystemMessage(content=system_message)] + state["messages"]
    else:
        messages = state["messages"]
    
    response = llm.invoke(messages)
    return {"messages": response}

def summarize_conversation(state: State):
    summary = state.get("summary", "")
    if summary:
        summary_message = (
            f"This is summary of the conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
    else:
        summary_message = "Create a summary of the conversation above:"
    
    messages = state["messages"] + [HumanMessage(content=summary_message)]
    response = llm.invoke(messages)

    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"summary": response.content, "messages": delete_messages}

def should_continue(state: State) -> Literal ["summarize_conversation", END]:
    
    """Return the next node to execute."""
    
    messages = state["messages"]
    
    if len(messages) > 6:
        return "summarize_conversation"
    
    return END

builder = StateGraph(State)
builder.add_node("conversation", call_model)
builder.add_node(summarize_conversation)

builder.add_edge(START, "conversation")
builder.add_conditional_edges("conversation", should_continue)
builder.add_edge("summarize_conversation", END)

memory = MemorySaver()

graph = builder.compile(checkpointer=memory)
graph.get_graph().draw_mermaid_png(output_file_path="agent/learning/streaming.png")

# config = {"configurable": {"thread_id": "2"}}

# input_message = HumanMessage(content="hi! I'm Lance")
# for event in graph.stream({"messages": [input_message]}, config, stream_mode="values"):
#     for m in event['messages']:
#         m.pretty_print()
#     print("---"*25)

# config = {"configurable": {"thread_id": "3"}}
# input_message = HumanMessage(content="Tell me about the 49ers NFL team")

# async def stream_events():
#     async for event in graph.astream_events({"messages": [input_message]}, config, version="v2"):
#         print(f"Node: {event['metadata'].get('langgraph_node','')}. Type: {event['event']}. Name: {event['name']}")

node_to_stream = 'conversation'
# config = {"configurable": {"thread_id": "4"}}
# input_message = HumanMessage(content="Tell me about the 49ers NFL team")
# async def stream_events():
#     async for event in graph.astream_events({"messages": [input_message]}, config, version="v2"):
#         # Get chat model tokens from a particular node 
#         if event["event"] == "on_chat_model_stream" and event['metadata'].get('langgraph_node','') == node_to_stream:
#             print(event["data"])

config = {"configurable": {"thread_id": "5"}}
input_message = HumanMessage(content="Tell me about the 49ers NFL team")
async def stream_events():
    async for event in graph.astream_events({"messages": [input_message]}, config, version="v2"):
        if event["event"] == "on_chat_model_stream" and event['metadata'].get('langgraph_node','') == node_to_stream:
            data = event["data"]
            print(data["chunk"].content, end="|")

asyncio.run(stream_events())

# input_message = HumanMessage(content="what's my name?")
# output = graph.invoke({"messages": [input_message]}, config) 
# for m in output['messages'][-1:]:
#     m.pretty_print()

# input_message = HumanMessage(content="i like the 49ers!")
# output = graph.invoke({"messages": [input_message]}, config) 
# for m in output['messages'][-1:]:
#     m.pretty_print()

# input_message = HumanMessage(content="i like Nick Bosa, isn't he the highest paid defensive player?")
# output = graph.invoke({"messages": [input_message]}, config) 
# for m in output['messages'][-1:]:
#     m.pretty_print()

# input_message = HumanMessage(content="I hate swimming.")
# output = graph.invoke({"messages": [input_message]}, config) 
# for m in output['messages'][-1:]:
#     m.pretty_print()

# input_message = HumanMessage(content="dogs are cute.")
# output = graph.invoke({"messages": [input_message]}, config) 
# for m in output['messages'][-1:]:
#     m.pretty_print()

# input_message = HumanMessage(content="what is my name")
# output = graph.invoke({"messages": [input_message]}, config) 
# for m in output['messages'][-1:]:
#     m.pretty_print()

print("📝📝📝📝📝summarizing :")
print(graph.get_state(config).values.get("summary",""))