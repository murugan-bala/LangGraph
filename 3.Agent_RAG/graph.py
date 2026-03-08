from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage
from rag import get_retriever

retriever = get_retriever(top_k=3)

class ChatState(TypedDict):
    messages: List

llm = ChatOllama(model="gpt-oss:20b")

CONFIDENCE_THRESHOLD = 0.7  # Only use RAG if confidence > 0.7

def agent_chat(state: ChatState):

    user_message = state["messages"][-1].content

    # Ask LLM if this is document-related and get confidence
    decision_prompt = f"""
You are an agent deciding if the question requires retrieving company documents.
Respond in JSON format: {{"decision": "RAG" or "LLM", "confidence": float between 0 and 1}}.

Question: "{user_message}"
"""
    decision_response = llm.invoke(decision_prompt).content

    import json
    try:
        decision_json = json.loads(decision_response)
        decision = decision_json.get("decision", "LLM").upper()
        confidence = float(decision_json.get("confidence", 0))
    except Exception:
        decision = "LLM"
        confidence = 0

    # Conditional logic based on confidence
    if decision == "RAG" and confidence >= CONFIDENCE_THRESHOLD:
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

    else:
        # Default LLM path
        response = llm.invoke(user_message)
        final_answer = response.content

    return {"messages": state["messages"] + [AIMessage(content=final_answer)]}


graph = StateGraph(ChatState)
graph.add_node("agent_chat", agent_chat)
graph.set_entry_point("agent_chat")
graph.add_edge("agent_chat", END)

app_graph = graph.compile()