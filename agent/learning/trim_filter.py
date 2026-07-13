from dotenv import load_dotenv
from pprint import pprint
from transformers import AutoTokenizer
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, get_buffer_string, trim_messages
from langchain_groq import ChatGroq
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END

load_dotenv()

# Real tokenizer for the model we're actually running (Qwen family), so trimming
# reflects true token counts instead of Groq/OpenAI approximations.
qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-32B-Instruct")

def qwen_token_counter(message: BaseMessage) -> int:
    return len(qwen_tokenizer.encode(get_buffer_string([message])))

messages = [AIMessage("Hi.", name="Bot", id="1")]
messages.append(HumanMessage("Hi.", name="Lance", id="2"))
messages = [AIMessage(f"So you said you were researching ocean mammals?", name="Bot", id="3")]
messages.append(HumanMessage(f"Yes, I know about whales. But what others should I learn about?", name="Lance", id="4"))

for m in messages:
    m.pretty_print()

llm = ChatGroq(model="qwen/qwen3.6-27b")
llm.invoke(messages)

def filter_messages(state: MessagesState):
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"messages": delete_messages} #add_message reducer is going to append these messages type remove to the state -> they will be deleted 

def chat_model_node(state: MessagesState):
    # filters what the model can see
    messages = trim_messages(
            state["messages"],
            max_tokens=100,
            strategy="last",
            token_counter=qwen_token_counter,
            allow_partial=False # If a message doesn't fit entirely, it's completely excluded rather than cut off
    )
    return {"messages": [llm.invoke(messages)]}

# def chat_model_node(state : MessagesState):
#     return {"messages": llm.invoke(state["messages"])}
#     # return {"messages": [llm.invoke(state["messages"][-1:])]} the llm wont see the other messages in the state

builder = StateGraph(MessagesState)
# builder.add_node("filter", filter_messages)
builder.add_node("chat_model", chat_model_node)
builder.add_edge(START, "chat_model")
# builder.add_edge(START, "filter")
# builder.add_edge("filter", "chat_model")
builder.add_edge("chat_model", END)
graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path="agent/learning/trim_filter.png")

print("🔴🔴🔴🔴output :")
output = graph.invoke({"messages": messages})
for m in output["messages"]:
    m.pretty_print()
