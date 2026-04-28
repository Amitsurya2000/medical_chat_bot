from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


#Load raw PDFS
DATA_PATH='Data/'
def load_pdf_files(Data):
    loader=DirectoryLoader(Data,
                           glob='*.pdf',
                           loader_cls=PyPDFLoader)
    document=loader.load()
    return document

document = load_pdf_files(Data=DATA_PATH)
print('lenght of pdf:',len(document))


#creats chunks
def creat_chunks(extracted_data):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,
                                                 chunk_overlap=50,)
    text_chunk=text_splitter.split_documents(extracted_data)
    return text_chunk

text_chunk=creat_chunks(extracted_data=document)
print('length of chunk:',len(text_chunk))



#creat vector embedding
def get_embedding_model():
    embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    return embedding_model

embedding_model=get_embedding_model()


#store embedding in FAISS
DB_FAISS_Path='vectorstore/db_faiss'
db=FAISS.from_documents(text_chunk,embedding_model)
db.save_local(DB_FAISS_Path)