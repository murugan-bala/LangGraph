import streamlit as st
from langchain_core.messages import HumanMessage
from graph import app_graph

st.title("Agent-based RAG + WebSearch Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

user_input = st.chat_input("Ask a question...")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    result = app_graph.invoke({"messages": st.session_state.messages})
    st.session_state.messages = result["messages"]

for msg in st.session_state.messages:
    role = "user" if msg.__class__.__name__ == "HumanMessage" else "assistant"
    st.chat_message(role).write(msg.content)