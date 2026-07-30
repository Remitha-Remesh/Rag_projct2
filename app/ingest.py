from app.document_loader import load_docx
from app.text_splitter import split_text
from app.embeddings import create_embeddings
from app.vector_store import save_faiss

DOC_PATH = DOC_PATH = "data/documents/bank_document.docx"

INDEX_PATH = "data/faiss.index"
DATA_PATH = "data/embeddings.pkl"

def ingest():
    text = load_docx(DOC_PATH)
    chunks = split_text(text)

    embeddings = create_embeddings(chunks)

    save_faiss(
        embeddings,
        chunks,
        INDEX_PATH,
        DATA_PATH
    )

    print("✅ Document ingestion completed")

if __name__ == "__main__":
    ingest()
