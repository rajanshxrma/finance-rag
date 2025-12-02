from config import settings
from ingest import embed_texts, _get_supabase

def retrieve(query, top_k=5, min_similarity=0.7):
    query_embedding = embed_texts([query])[0]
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

    return results
