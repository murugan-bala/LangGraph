from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from rag import get_retriever
# from tools import web_search_tool
from tools import web_search
import json

retriever = get_retriever(top_k=3)
llm = ChatOllama(model="gpt-oss:20b")
CONFIDENCE_THRESHOLD = 0.7

class ChatState(TypedDict):
    messages: List

def agent_chat(state: ChatState):
    user_message = state["messages"][-1].content

    decision_prompt = f"""
You are an intelligent agent. Decide which tool to use for this question.
Options: "RAG" for company documents, "WebSearch" for general online info, "LLM" for normal answer.
Respond ONLY in JSON format: {{"tool": "RAG"/"WebSearch"/"LLM", "confidence": float 0-1}}

Question: "{user_message}"
"""
    decision_response = llm.invoke(decision_prompt).content

    try:
        decision_json = json.loads(decision_response)
        tool = decision_json.get("tool", "LLM")
        confidence = float(decision_json.get("confidence", 0))
    except Exception:
        tool = "LLM"
        confidence = 0

    if tool == "RAG" and confidence >= CONFIDENCE_THRESHOLD:
        docs = retriever.invoke(user_message)
        context = ""
        sources = []
        for doc in docs:
            context += doc.page_content + "\n\n"
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "N/A")
            sources.append(f"{source} (page {page})")
        prompt = f"""
You are a helpful assistant. Answer the question using ONLY the following context.
If the answer is not in the context, say "I could not find this in the documents."

Context:
{context}

Question:
{user_message}
"""
        response = llm.invoke(prompt)
        final_answer = response.content + "\n\nSources:\n" + "\n".join(set(sources))

    elif tool == "WebSearch" and confidence >= CONFIDENCE_THRESHOLD:
        search_result = web_search(user_message)
        final_answer = f"Based on web search:\n{search_result}"

    else:
        response = llm.invoke(user_message)
        final_answer = response.content

    return {"messages": state["messages"] + [AIMessage(content=final_answer)]}

graph = StateGraph(ChatState)
graph.add_node("agent_chat", agent_chat)
graph.set_entry_point("agent_chat")
graph.add_edge("agent_chat", END)
app_graph = graph.compile()
