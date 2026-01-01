import openai
from supabase import create_client
from config import settings
from cache import EmbeddingCache

# lazy init
_openai_client = None
_supabase_client = None
_embedding_cache = EmbeddingCache(max_size=512)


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

    # check cache first
    for i, text in enumerate(texts):
        cached = _embedding_cache.get(text)
        if cached is not None:
            embeddings[i] = cached
        else:
            uncached_indices.append(i)

    # batch embed uncached texts
    for start in range(0, len(uncached_indices), batch_size):
        batch_indices = uncached_indices[start:start + batch_size]
        batch_texts = [texts[i] for i in batch_indices]

        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=batch_texts,
        )

        for j, idx in enumerate(batch_indices):
            embedding = response.data[j].embedding
            embeddings[idx] = embedding
            _embedding_cache.put(texts[idx], embedding)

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


def get_embedding_cache_stats():
    return _embedding_cache.get_stats()
