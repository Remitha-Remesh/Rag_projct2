from fastapi import FastAPI
import os
from pydantic import BaseModel
from app.rag_pipeline import RAGPipeline

rag = RAGPipeline(
    embeddings_path="data/embeddings.pkl",
    index_path="data/faiss.index",
    groq_api_key=os.getenv("GROQ_API_KEY")
   
)

app = FastAPI(title="RAG API")

class QuestionRequest(BaseModel):
    question: str

@app.post("/ask")
def ask_question(req: QuestionRequest):
    return rag.ask(req.question)

@app.get("/health")
def health_check():
    return {"status": "ok"}




