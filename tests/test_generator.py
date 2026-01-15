import pytest
from generator import generate_answer, Answer, Citation

def test_generate_answer_empty_context():
    # test fallback when no chunks retrieved
    answer = generate_answer("what did i spend?", [])
    
    assert isinstance(answer, Answer)
    assert "i don't have information" in answer.text.lower()
    assert len(answer.citations) == 0
    assert answer.confidence == 0.0
    assert answer.source_count == 0

def test_generator_prompt_building(monkeypatch):
    # mock the openai call to test prompt building
    class MockMessage:
        content = "mocked response based on context"
        
    class MockChoice:
        message = MockMessage()
        
    class MockResponse:
        choices = [MockChoice()]
        
    class MockCompletions:
        def create(self, **kwargs):
            self.last_kwargs = kwargs
            return MockResponse()
            
    class MockChat:
        def __init__(self):
            self.completions = MockCompletions()
            
    class MockClient:
        def __init__(self, **kwargs):
            self.chat = MockChat()
            
    # patch the get_client function
    import generator
    generator._client = MockClient()
    
    chunks = [
        {"content": "groceries: $50", "page": 1, "chunk_index": 0, "similarity": 0.9, "source_file": "stmt.pdf"},
        {"content": "gas: $30", "page": 2, "chunk_index": 1, "similarity": 0.8, "source_file": "stmt.pdf"}
    ]
    
    answer = generate_answer("what did i buy?", chunks)
    
    # check that we parsed citations correctly
    assert len(answer.citations) == 2
    assert answer.citations[0].page == 1
    assert answer.citations[1].page == 2
    
    # check confidence (avg of 0.9 and 0.8)
    assert answer.confidence == 0.85
