from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from rag import load_documents
from langchain_core.messages import AIMessage

retriever = load_documents()

class ChatState(TypedDict):
    messages: List

llm = ChatOllama(model="gpt-oss:20b")

def chatbot(state: ChatState):

    question = state["messages"][-1].content

    docs = retriever.invoke(question)

    context = ""
    sources = []

    for doc in docs:
        context += doc.page_content + "\n\n"

        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "N/A")

        sources.append(f"{source} (page {page})")

    prompt = f"""
You are a helpful assistant answering questions using company documents.

Use ONLY the provided context.

If the answer is not found, say:
"I could not find this information in the documents."

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    source_text = "\n\nSources:\n" + "\n".join(set(sources))

    final_answer = response.content + source_text

    return {"messages": state["messages"] + [AIMessage(content=final_answer)]}


graph = StateGraph(ChatState)

graph.add_node("chatbot", chatbot)
graph.set_entry_point("chatbot")
graph.add_edge("chatbot", END)

app_graph = graph.compile()