import streamlit as st
import tempfile
import time
import os
from ingest import ingest_pdf, get_embedding_cache_stats
from retriever import retrieve, get_retriever_cache_stats
from generator import generate_answer
from config import settings

st.set_page_config(
    page_title="Finance RAG Assistant",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("💸 AI Personal Finance Assistant")
st.markdown("ask questions about your bank statements in plain english.")

# sidebar
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload PDF Statement", type=["pdf"])

    if uploaded_file is not None:
        if st.button("Process Document"):
            with st.spinner("chunking and embedding..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                try:
                    start_time = time.time()
                    chunks_stored = ingest_pdf(tmp_path, source_name=uploaded_file.name)
                    duration = time.time() - start_time
                    st.success(f"ingested {chunks_stored} chunks in {duration:.2f}s")
                except Exception as e:
                    st.error(f"error processing document: {str(e)}")
                finally:
                    os.unlink(tmp_path)

    st.divider()
    st.header("Cache Stats")
    
    # retreiver stats
    retriever_stats = get_retriever_cache_stats()
    st.subheader("Query Cache")
    st.metric("Hits", retriever_stats["hits"])
    st.metric("Misses", retriever_stats["misses"])
    st.metric("Hit Rate", f"{retriever_stats['hit_rate'] * 100:.1f}%")
    
    # embedding stats
    emb_stats = get_embedding_cache_stats()
    st.subheader("Embedding Cache")
    st.metric("Cached", emb_stats["cached_embeddings"])
    st.metric("Saved API Calls", emb_stats["saved_api_calls"])

# chat interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("citations"):
            with st.expander(f"view {message['source_count']} source passages"):
                for cit in message["citations"]:
                    st.markdown(f"**[{cit.source_file} - Page {cit.page}, Chunk {cit.chunk_index}]**")
                    st.caption(cit.text_snippet)

# chat input
if prompt := st.chat_input("how much did i spend on groceries last month?"):
    # add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # generate response
    with st.chat_message("assistant"):
        with st.spinner("retrieving context..."):
            retrieval_start = time.time()
            chunks = retrieve(prompt)
            retrieval_time = time.time() - retrieval_start
            
        with st.spinner("generating answer..."):
            gen_start = time.time()
            answer = generate_answer(prompt, chunks)
            gen_time = time.time() - gen_start
            
        total_time = retrieval_time + gen_time
        
        # display answer
        st.markdown(answer.text)
        
        # display metadata
        if answer.citations:
            st.caption(f"⏱️ retrieved in {retrieval_time:.3f}s | generated in {gen_time:.3f}s | total: {total_time:.3f}s | confidence: {answer.confidence:.2f}")
            with st.expander(f"view {answer.source_count} source passages"):
                for cit in answer.citations:
                    st.markdown(f"**[{cit.source_file} - Page {cit.page}, Chunk {cit.chunk_index}]**")
                    st.caption(cit.text_snippet)

        # save to history
        st.session_state.messages.append({
            "role": "assistant", 
            "content": answer.text,
            "citations": answer.citations,
            "source_count": answer.source_count,
            "confidence": answer.confidence
        })
