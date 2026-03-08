import os
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

VECTOR_DB_PATH = "vectorstore"

def load_documents():

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    if os.path.exists(VECTOR_DB_PATH):
        vectorstore = FAISS.load_local(
            VECTOR_DB_PATH,
            embeddings,
            allow_dangerous_deserialization=True
        )
        return vectorstore.as_retriever(search_kwargs={"k":3})

    docs = []

    pdf1 = PyPDFLoader("docs/Config steps - FernTel IP Phones.pdf").load()
    pdf2 = PyPDFLoader("docs/FernTel IP4  IP160 – User manual 1.pdf").load()
    # docx = Docx2txtLoader("docs/file3.docx").load()

    docs.extend(pdf1)
    docs.extend(pdf2)
    # docs.extend(docx)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    split_docs = splitter.split_documents(docs)

    vectorstore = FAISS.from_documents(split_docs, embeddings)

    vectorstore.save_local(VECTOR_DB_PATH)

    return vectorstore.as_retriever(search_kwargs={"k":3})