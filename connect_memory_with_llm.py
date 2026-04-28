import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get('GROQ_API_KEY')

# ✅ Groq LLM — No HuggingFace LLM at all
def load_llm():
    llm = ChatGroq(
        model="llama-3.1-8b-instant",   # <-- only this line changed
        groq_api_key=GROQ_API_KEY,
        temperature=0.5,
        max_tokens=512
    )
    return llm
# Prompt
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

# ✅ HuggingFace only for Embeddings (not LLM)
DB_FAISS_PATH = 'vectorstore/db_faiss'
embedding_model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2'
)
db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(search_kwargs={'k': 3})
llm = load_llm()

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Chain
qa_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("=" * 50)
print("Welcome to MedoBot!")
print("Type 'exit' to quit.")
print("=" * 50)

while True:
    user_query = input("\nYou: ")
    if user_query.lower() == 'exit':
        break
    response = qa_chain.invoke(user_query)
    print(f"\nMedoBot: {response}")
    print("-" * 50)