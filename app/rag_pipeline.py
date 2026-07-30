



#working
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq

from app.evaluation import evaluate_answer


class RAGPipeline:
    def __init__(
        self,
        embeddings_path: str,
        index_path: str,
        groq_api_key: str = None
    ):
        # ---------------- Load stored chunks ----------------
        with open(embeddings_path, "rb") as f:
            self.texts = pickle.load(f)

        if not isinstance(self.texts, list):
            raise ValueError("embeddings.pkl must contain a list of text chunks")

        # ---------------- Load FAISS index ----------------
        self.index = faiss.read_index(index_path)

        # ---------------- Load embedding model ----------------
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")

        # ---------------- Initialize Groq client ----------------
        if groq_api_key:
            self.client = Groq(api_key=groq_api_key)
        else:
            self.client = None

    # ---------------------------------------------------------
    # LLM Answer Generation
    # ---------------------------------------------------------
    def generate_answer(self, question: str, context_chunks: list[str]) -> str:
        if not self.client:
            raise ValueError("Groq API key not provided")

        context = "\n\n".join(context_chunks)

        prompt = f"""
Answer ONLY from the context below.
If the answer is not present, say "Answer not found in document".

Context:
{context}

Question:
{question}
"""

        response = self.client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )

        return response.choices[0].message.content.strip()

    # ---------------------------------------------------------
    # RAG Ask Function (with automatic evaluation)
    # ---------------------------------------------------------
    def ask(
        self,
        query: str,
        top_k: int = 5
    ) -> dict:
        # -------- Embed query --------
        query_embedding = self.embedder.encode([query])
        query_embedding = query_embedding / np.linalg.norm(
            query_embedding, axis=1, keepdims=True
        )

        # -------- Retrieve chunks --------
        distances, indices = self.index.search(query_embedding, top_k)
        retrieved_chunks = [
            self.texts[i] for i in indices[0] if i < len(self.texts)
        ]

        # -------- Generate answer --------
        answer = self.generate_answer(query, retrieved_chunks)

        # -------- Build response --------
        response = {
            "question": query,
            "answer": answer,
            # "contexts": retrieved_chunks
        }

        # -------- Automatic Evaluation --------
        # Use all retrieved chunks concatenated as "pseudo-reference"
        pseudo_reference = "\n".join(retrieved_chunks)
        response["evaluation"] = evaluate_answer(
            predicted=answer,
            reference=pseudo_reference
        )

        return response



