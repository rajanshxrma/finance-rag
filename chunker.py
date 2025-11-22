from dataclasses import dataclass, field
import pdfplumber


@dataclass
class Chunk:
    text: str
    page: int
    index: int
    source_file: str
    metadata: dict = field(default_factory=dict)


def chunk_text(text, chunk_size=500, overlap=50):
    """sliding window chunker with overlap"""
    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def extract_pdf_text(file_path):
    """extract text from pdf, page by page"""
    pages = []
    with pdfplumber.open(file_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append({"page": i + 1, "text": text})
    return pages


def chunk_pdf(file_path, chunk_size=500, overlap=50, source_name=None):
    """full pipeline: pdf -> pages -> chunks with metadata"""
    if source_name is None:
        source_name = str(file_path)

    pages = extract_pdf_text(file_path)
    all_chunks = []
    chunk_index = 0

    for page_data in pages:
        text_chunks = chunk_text(page_data["text"], chunk_size, overlap)
        for text in text_chunks:
            all_chunks.append(Chunk(
                text=text,
                page=page_data["page"],
                index=chunk_index,
                source_file=source_name,
            ))
            chunk_index += 1

    return all_chunks
