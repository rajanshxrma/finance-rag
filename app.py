import streamlit as st
import tempfile
import os
from ingest import ingest_pdf
from config import settings

st.title("💸 AI Personal Finance Assistant")

uploaded_file = st.file_uploader("Upload PDF Statement", type=["pdf"])

if uploaded_file is not None:
    if st.button("Process Document"):
        with st.spinner("chunking and embedding..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                chunks_stored = ingest_pdf(tmp_path, source_name=uploaded_file.name)
                st.success(f"ingested {chunks_stored} chunks")
            except Exception as e:
                st.error(f"error processing document: {str(e)}")
            finally:
                os.unlink(tmp_path)
