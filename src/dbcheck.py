from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

# List all existing collections
vector_store = Chroma(embedding_function=embeddings, persist_directory="institute_db")
vectordb = Chroma(embedding_function=embeddings, collection_name="fees", persist_directory="institute_db")
all_docs = vectordb.get(include=['documents'])  # Returns all documents with metadata
for doc in all_docs['documents']:
    print(doc)  # print first 200 chars of each document
    print("next")