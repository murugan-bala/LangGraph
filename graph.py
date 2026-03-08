from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import MemorySaver

class ChatState(TypedDict):
    messages: List[BaseMessage]

llm = ChatOllama(model="gpt-oss:20b")

def chatbot(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

graph = StateGraph(ChatState)

graph.add_node("chatbot", chatbot)
graph.set_entry_point("chatbot")
graph.add_edge("chatbot", END)

# Add memory
memory = MemorySaver()

app_graph = graph.compile(checkpointer=memory)