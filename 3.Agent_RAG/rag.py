import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
import streamlit as st

VECTOR_DB_PATH = "vectorstore"

@st.cache_resource
def get_retriever(top_k: int = 3):
    """
    Load vectorstore once and return retriever.
    """
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    if os.path.exists(VECTOR_DB_PATH):
        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        return vectorstore.as_retriever(search_kwargs={"k": top_k})

    # Load docs
    docs = []
    pdf1 = PyPDFLoader("docs/Config steps - FernTel IP Phones.pdf").load()
    pdf2 = PyPDFLoader("docs/FernTel IP4  IP160 – User manual 1.pdf").load()
    # docx = Docx2txtLoader("docs/file3.docx").load()

    docs.extend(pdf1)
    docs.extend(pdf2)
    # docs.extend(docx)

    # Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    split_docs = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(split_docs, embeddings)
    vectorstore.save_local(VECTOR_DB_PATH)

    return vectorstore.as_retriever(search_kwargs={"k": top_k})