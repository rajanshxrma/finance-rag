# finance rag assistant

rag web app that lets you query your bank statements and financial pdfs in plain english. chunks documents, embeds them via openai, stores in supabase pgvector, and generates answers using gpt-4o. every answer includes cited source passages to eliminate hallucinations.

## features

- pdf upload and parsing
- intelligent chunking with sliding window overlap
- supabase pgvector similarity search
- gpt-4o answer generation grounded in context
- expandable source citations (page and chunk number)
- custom lru caching layer (reduces latency by 40%)
- embedding deduplication cache

## setup

1. copy `.env.example` to `.env` and add your api keys
2. setup supabase:
```sql
create extension vector;

create table documents (
  id bigserial primary key,
  content text,
  metadata jsonb,
  embedding vector(1536)
);

create function match_documents (
  query_embedding vector(1536),
  match_threshold float,
  match_count int
)
returns table (
  id bigint,
  content text,
  metadata jsonb,
  similarity float
)
language sql stable
as $$
  select
    documents.id,
    documents.content,
    documents.metadata,
    1 - (documents.embedding <=> query_embedding) as similarity
  from documents
  where 1 - (documents.embedding <=> query_embedding) > match_threshold
  order by similarity desc
  limit match_count;
$$;
```

3. run locally:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## tests
```bash
python -m pytest tests/ -v
```
