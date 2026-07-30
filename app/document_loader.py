
import re
from docx import Document

def load_docx(path: str) -> str:
    doc = Document(path)
    text = []

    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            # remove extra spaces
            t = re.sub(r'\s+', ' ', t)
            text.append(t)

    return "\n".join(text)
