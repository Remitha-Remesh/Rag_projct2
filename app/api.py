from fastapi import FastAPI
from app.rag_pipeline import retrieve, load_store

app = FastAPI()

index, chunks = load_store(
    "data/faiss.index",
    "data/embeddings.pkl"
)

@app.post("/ask")
def ask(question: str):
    docs = retrieve(question, index, chunks)
    return {
        "question": question,
        "context": docs
    }
