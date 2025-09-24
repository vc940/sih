from langgraph.graph import StateGraph
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from typing import TypedDict, List
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv
import time

load_dotenv()

# --- FIX: Correctly define TypedDict and keep only types ---
class GraphState(TypedDict):
    query: str
    docs: List[Document]
    summary: str
    analysis: str
    recommendation: str
    report: str
    node: str
    conv: str
    best_instance: str
    collection: str
    retrieved_info: List[Document]
    response: str

# --- FIX: Move embeddings & vectordb initialization outside TypedDict ---
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
llm = GoogleGenerativeAI(model="gemini-1.5-flash")

# Initialize a default vector store for fallback
vectordb = Chroma(embedding_function=embeddings, collection_name='school', persist_directory="institute_db")

builder = StateGraph(GraphState)


def summarize_node(state):
    time.sleep(2)
    chunks = "\n\n".join([doc.page_content for doc in state["docs"]])
    prompt_template = PromptTemplate(
        input_variables=["prompt", "chunks"],
        template="""
        You are a summarizer node used in a RAG system, which is made for answering the query of school related things. 
        Summarize the best info for the user from the retrieved chunks, relevant to the prompt.

        chunks:
        {chunks}
        prompt:
        {prompt}
        """
    )
    prompt_text = prompt_template.format(prompt=state["query"], chunks=chunks)
    summary_result = llm.invoke(prompt_text)
    state["summary"] = summary_result.content if hasattr(summary_result, "content") else str(summary_result)
    return state


def collection_decider(state):
    time.sleep(2)
    prompt_template = PromptTemplate(
        input_variables=["prompt"],
        template="""
        You are a routing node in a RAG system used for query response for school. 
        Based on the user query, decide which type of collection you have to jump.

        Available collections are:
        1) fees
        2) notices
        3) timetable
        4) holiday
        5) others

        Query: {prompt}
        Return only one of the collection names.
        """
    )
    prompt_text = prompt_template.format(prompt=state["query"])
    collection_result = llm.invoke(prompt_text)
    state["collection"] = collection_result.content if hasattr(collection_result, "content") else str(collection_result)
    print(state["collection"])
    return state


def retriever_node(state):
    time.sleep(2)  # Simulate some processing delay
    query = state["query"]
    collection_name = state["collection"]
    collection_name = ' '.join(collection_name.split())


    print(f"Querying collection: {collection_name}",len(collection_name))

    vectordb = Chroma(
        embedding_function=embeddings,
        collection_name=collection_name,
        persist_directory="/home/vc940/Work/sih/institute_db"
    )
    all_docs = vectordb.get(include=['documents'])
    print(f"Number of documents in collection '{collection_name}': {len(all_docs['documents'])}")

    # Perform similarity search
    results = vectordb.similarity_search(query, k=5)
    state["retrieved_info"] = results
    state["docs"] = results
    print(f"Search results: {results}")
    return state

def query_response(state):
    prompt_template = PromptTemplate(
        input_variables=["summary", "prompt"],
        template="""
        You are an analysis node in a RAG system which is made for answering the query of school related things. 
        Based on the summary provided, analyze and give the best possible answer to the user query.

        summary:
        {summary}

        prompt:
        {prompt}

        behave such that you are seating at the reception of the school and answering the query of the user. if you don't know the answer, just say "I don't know" or "I am not sure about that". Do not make up any answer.
        """
    )
    prompt_text = prompt_template.format(summary=state["summary"], prompt=state["query"])
    response_result = llm.invoke(prompt_text)
    state["response"] = response_result.content if hasattr(response_result, "content") else str(response_result)
    return state


# --- Build the graph properly ---
builder.add_node("collection_decider", collection_decider)
builder.add_node("retriever_node", retriever_node)
builder.add_node("summarize_node", summarize_node)
builder.add_node("query_response", query_response)

builder.add_edge("collection_decider", "retriever_node")
builder.add_edge("retriever_node", "summarize_node")
builder.add_edge("summarize_node", "query_response")

builder.set_entry_point('collection_decider')
builder.set_finish_point("query_response")
graph = builder.compile()

if __name__ == "__main__":
    initial_state: GraphState = {
    "query": "is there holiday on 15th august?",
    "docs": [],
    "summary": "",
    "analysis": "",
    "recommendation": "",
    "report": "",
    "node": "",
    "conv": "",
    "best_instance": "",
    "collection": "",
    "retrieved_info": [],
    "response": ""
    }


    final_state = graph.invoke(initial_state)
    print("Response:", final_state["response"])