import openai
from supabase import create_client
from config import settings


# lazy init
_openai_client = None
_supabase_client = None



def _get_openai():
    global _openai_client
    if _openai_client is None:
        _openai_client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai_client


def _get_supabase():
    global _supabase_client
    if _supabase_client is None:
        _supabase_client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
    return _supabase_client


def embed_texts(texts, batch_size=100):
    """embed a list of texts using openai, with caching"""
    client = _get_openai()
    embeddings = [None] * len(texts)
    uncached_indices = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=batch,
        )
        for j, embedding_obj in enumerate(response.data):
            embeddings[start + j] = embedding_obj.embedding

    return embeddings


def store_chunks(chunks, embeddings):
    """upsert chunks + embeddings to supabase documents table"""
    supabase = _get_supabase()

    rows = []
    for chunk, embedding in zip(chunks, embeddings):
        rows.append({
            "content": chunk.text,
            "embedding": embedding,
            "metadata": {
                "page": chunk.page,
                "chunk_index": chunk.index,
                "source_file": chunk.source_file,
            },
        })

    # batch insert
    supabase.table("documents").insert(rows).execute()
    return len(rows)


def ingest_pdf(file_path, chunk_size=None, overlap=None):
    """full ingest pipeline: pdf -> chunk -> embed -> store"""
    from chunker import chunk_pdf

    cs = chunk_size or settings.CHUNK_SIZE
    ov = overlap or settings.CHUNK_OVERLAP

    chunks = chunk_pdf(file_path, chunk_size=cs, overlap=ov)
    if not chunks:
        return 0

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)
    stored = store_chunks(chunks, embeddings)

    return stored



