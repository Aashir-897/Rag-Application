import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter

loader = PyPDFLoader("Adventures of Sherlock Holmes.pdf")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
documents = text_splitter.split_documents(documents)

os.environ["OPENAI_API_KEY"] = os.environ["HUGGINGFACEHUB_API_TOKEN"] 

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


db = FAISS.from_documents(documents, embeddings)
retriever = db.as_retriever()

llm = ChatOpenAI(
    model="meta-llama/Llama-3.1-8B-Instruct:cerebras",  
    openai_api_base="https://router.huggingface.co/v1", 
    temperature=0
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

query = "summarize first story of the book"
result = qa.invoke(query)

print("Answer:", result)

