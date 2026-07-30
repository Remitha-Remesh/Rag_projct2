def split_text(text, chunk_size=500, overlap=50):
    paragraphs = text.split("\n")
    chunks = []
    current = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current) + len(para) <= chunk_size:
            current += " " + para
        else:
            chunks.append(current.strip())
            current = current[-overlap:] + " " + para  # keep small overlap
    if current.strip():
        chunks.append(current.strip())
    return chunks
