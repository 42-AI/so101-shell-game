from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage

class State(TypedDict):
    input: str
    human_feedback: str

def step_1(state: State) -> State:
    print("---Step 1---")
    return state

def step_2(state: State) -> State:
    if len(state["input"]) > 5:
        feedback = interrupt(f"Received input that is longer than 5 characters: {state['input']}")
        return {"input": state["input"], "human_feedback": feedback}
    print("---Step 2---")
    return state

def step_3(state: State) -> State:
    print("---Step 3---")
    return state

builder = StateGraph(State)
builder.add_node("step_1", step_1)
builder.add_node("step_2", step_2)
builder.add_node("step_3", step_3)

builder.add_edge(START, "step_1")
builder.add_edge("step_1", "step_2")
builder.add_edge("step_2", "step_3")
builder.add_edge("step_3", END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)

initial_input = {"input": "hello world"}
thread_config = {"configurable": {"thread_id": "1"}}

for event in graph.stream(initial_input, thread_config, stream_mode="values"):
    print(event)

print("----------")

for event in graph.stream(Command(resume="ok, continue anyway"), thread_config, stream_mode="values"):
    print(event)

print("----------")

print(graph.get_state({'configurable': {'thread_id': '1'}}))

# history with snapshots
all_states = [s for s in graph.get_state_history(thread_config)]
print(len(all_states))

# replay
to_replay = all_states[-2]
for event in graph.stream(None, to_replay.config, stream_mode="values"):
    event['messages'][-1].pretty_print()

# fork
to_fork = all_states[-2]
fork_config = graph.update_state(
    to_fork.config,
    {"messages": [HumanMessage(content='Multiply 5 and 3', id=to_fork.values["messages"][0].id)]},
)