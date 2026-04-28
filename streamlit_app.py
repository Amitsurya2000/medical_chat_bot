import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# Page configuration
st.set_page_config(page_title="MedoBot", page_icon="🩺", layout="centered")

# Title and description
st.title("🩺 MedoBot - Medical Assistant")
st.markdown("Ask me anything based on your medical documents. I'll answer using only the provided context.")
st.divider()

# -------------------------------------------------------------------
# Cached resources (loaded only once)
# -------------------------------------------------------------------
@st.cache_resource
def load_embeddings():
    """Load HuggingFace embeddings model."""
    return HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2'
    )

@st.cache_resource
def load_vectorstore():
    """Load FAISS vectorstore from disk."""
    embeddings = load_embeddings()
    DB_FAISS_PATH = 'vectorstore/db_faiss'
    return FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

@st.cache_resource
def load_llm():
    """Load Groq LLM."""
    return ChatGroq(
        model="llama-3.1-8b-instant",   # working model
        groq_api_key=GROQ_API_KEY,
        temperature=0.5,
        max_tokens=512
    )

# -------------------------------------------------------------------
# Build the QA chain
# -------------------------------------------------------------------
def get_qa_chain():
    """Return the runnable QA chain."""
    retriever = load_vectorstore().as_retriever(search_kwargs={'k': 3})
    llm = load_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(
            """You are a medical assistant.
Use ONLY the information from the context below to answer.
If the answer is not in the context, say: I don't know.
Do NOT make up any medical information.

Context: {context}"""
        ),
        HumanMessagePromptTemplate.from_template("{question}")
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    qa_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return qa_chain

# -------------------------------------------------------------------
# Chat interface
# -------------------------------------------------------------------
# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Get user input
if user_query := st.chat_input("Ask your medical question..."):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
    
    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                qa_chain = get_qa_chain()   # cached after first call
                response = qa_chain.invoke(user_query)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                error_msg = f"⚠️ An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Optional: Clear chat button
if st.sidebar.button("Clear Chat History"):
    st.session_state.messages = []
    st.rerun()