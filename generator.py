import openai
from dataclasses import dataclass
from config import settings


@dataclass
class Citation:
    page: int
    chunk_index: int
    source_file: str
    text_snippet: str


@dataclass
class Answer:
    text: str
    citations: list
    confidence: float
    source_count: int


# lazy init
_client = None


def _get_client():
    global _client
    if _client is None:
        _client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
    return _client


SYSTEM_PROMPT = """you are a personal finance assistant that answers questions about the user's bank statements and financial documents.

rules:
- ONLY answer based on the provided context passages below
- cite every claim with [Page X, Chunk Y] references
- if the context doesn't contain relevant information, say "i don't have information about that in your uploaded documents"
- be concise and specific with dollar amounts, dates, and transaction details
- never make up transactions or amounts that aren't in the context
- if asked about trends, only reference data you can actually see"""


def generate_answer(query, retrieved_chunks):
    """generate a grounded answer with citations from retrieved context"""
    if not retrieved_chunks:
        return Answer(
            text="i don't have information about that in your uploaded documents. try uploading a relevant bank statement first.",
            citations=[],
            confidence=0.0,
            source_count=0,
        )

    # build context from retrieved chunks
    context_parts = []
    citations = []

    for i, chunk in enumerate(retrieved_chunks):
        label = f"[Page {chunk['page']}, Chunk {chunk['chunk_index']}]"
        context_parts.append(f"{label}:\n{chunk['content']}")

        citations.append(Citation(
            page=chunk["page"],
            chunk_index=chunk["chunk_index"],
            source_file=chunk.get("source_file", ""),
            text_snippet=chunk["content"][:150],
        ))

    context = "\n\n---\n\n".join(context_parts)

    client = _get_client()
    response = client.chat.completions.create(
        model=settings.LLM_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"context:\n{context}\n\nquestion: {query}"},
        ],
    )

    answer_text = response.choices[0].message.content

    # estimate confidence from similarity scores
    avg_similarity = sum(c["similarity"] for c in retrieved_chunks) / len(retrieved_chunks)

    return Answer(
        text=answer_text,
        citations=citations,
        confidence=round(avg_similarity, 3),
        source_count=len(retrieved_chunks),
    )
