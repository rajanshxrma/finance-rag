import openai
from config import settings

_openai_client = None

def _get_openai():
    global _openai_client
    if _openai_client is None:
        _openai_client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai_client

def embed_texts(texts, batch_size=100):
    client = _get_openai()
    embeddings = [None] * len(texts)
    
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=batch,
        )
        for j, embedding_obj in enumerate(response.data):
            embeddings[start + j] = embedding_obj.embedding
            
    return embeddings
