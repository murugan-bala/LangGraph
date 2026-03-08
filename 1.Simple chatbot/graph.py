from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

class ChatState(TypedDict):
    messages: List

llm = ChatOllama(model="gpt-oss:20b")

def chatbot(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

graph = StateGraph(ChatState)

graph.add_node("chatbot", chatbot)
graph.set_entry_point("chatbot")
graph.add_edge("chatbot", END)

app_graph = graph.compile()