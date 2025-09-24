from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
import warnings
import re

warnings.filterwarnings("ignore")
load_dotenv()

DIR_PATH = "docs"
folders = os.listdir(DIR_PATH)
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

def sanitize_collection_name(name):
    name = re.sub(r'[^a-zA-Z0-9_-]', '_', name)
    if len(name) < 3:
        name = name + '_'*(3-len(name))
    elif len(name) > 63:
        name = name[:63]
    return name

for folder in folders:
    collection_name = sanitize_collection_name(folder)
    print(f"Using collection name: {collection_name}")
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory="institute_db"
    )

    folder_path = os.path.join(DIR_PATH, folder)
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=10000,
            chunk_overlap=50
        )
        docs = text_splitter.split_documents(documents)

        vector_store.add_documents(docs)
        print(f"File {file} successfully read and stored in Chroma!")