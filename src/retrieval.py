from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings,GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

embedding_model =GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
def retrieve(query, collection_name):
    vector_store = Chroma(embedding_function=embedding_model, collection_name='school',persist_directory="institute_db" )
    results = vector_store.similarity_search(query, k=3)
    return results

if __name__ == "__main__":
    query = "What is the capital of France?"
    collection_name = "school"
    results = retrieve(query, collection_name)
    for result in results:
        print(result.page_content)