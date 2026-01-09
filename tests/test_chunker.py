import pytest
from chunker import chunk_text

def test_chunk_text_basic():
    text = "a" * 100
    chunks = chunk_text(text, chunk_size=30, overlap=10)
    
    # 0-30, 20-50, 40-70, 60-90, 80-100
    assert len(chunks) == 5
    assert len(chunks[0]) == 30
    assert len(chunks[-1]) <= 30

def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []

def test_chunk_text_no_overlap():
    text = "a" * 100
    chunks = chunk_text(text, chunk_size=50, overlap=0)
    assert len(chunks) == 2
    assert len(chunks[0]) == 50
    assert len(chunks[1]) == 50

def test_chunk_text_smaller_than_size():
    text = "hello"
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == "hello"
