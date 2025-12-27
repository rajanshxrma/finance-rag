from config import settings
from ingest import embed_texts, _get_supabase
from cache import QueryCache

# shared query cache
_query_cache = QueryCache(
    max_size=settings.CACHE_MAX_SIZE,
    ttl_seconds=settings.CACHE_TTL_SECONDS,
)


def retrieve(query, top_k=5, min_similarity=0.7):
    """embed query and search supabase pgvector for similar chunks"""

    # check cache first
    cache_key = f"{query}::{top_k}::{min_similarity}"
    cached = _query_cache.get(cache_key)
    if cached is not None:
        return cached

    # embed the query
    query_embedding = embed_texts([query])[0]

    # rpc call to supabase match_documents function
    supabase = _get_supabase()
    response = supabase.rpc("match_documents", {
        "query_embedding": query_embedding,
        "match_threshold": min_similarity,
        "match_count": top_k,
    }).execute()

    results = []
    for row in response.data or []:
        results.append({
            "content": row["content"],
            "similarity": row["similarity"],
            "page": row["metadata"].get("page", 0),
            "chunk_index": row["metadata"].get("chunk_index", 0),
            "source_file": row["metadata"].get("source_file", ""),
        })

    # cache the results
    _query_cache.put(cache_key, results)

    return results


def get_retriever_cache_stats():
    return _query_cache.get_stats()


def clear_cache():
    _query_cache.clear()
