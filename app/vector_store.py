import faiss
import pickle
import numpy as np

def save_faiss(embeddings, chunks, index_path, data_path):
    # Normalize embeddings for cosine similarity
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product = cosine

    index.add(embeddings)

    faiss.write_index(index, index_path)

    with open(data_path, "wb") as f:
        pickle.dump(chunks, f)

