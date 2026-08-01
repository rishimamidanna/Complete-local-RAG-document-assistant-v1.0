import pytest
from langchain_core.documents import Document
from langchain_core.prompt_values import ChatPromptValue
from app.generation.prompt_builder import format_context, build_rag_prompt

def test_context_formatting_contains_labels_content_metadata():
    """1. Context contains source labels, content and metadata."""
    doc = Document(
        page_content="This is some document content.",
        metadata={
            "filename": "guide.pdf",
            "page_number": 2,
            "chunk_number": 3
        }
    )
    
    # Test document with full metadata
    result = format_context([(doc, 0.95)])
    assert "[Source 1]" in result
    assert "Filename: guide.pdf" in result
    assert "Page: 2" in result
    assert "Chunk: 3" in result
    assert "Content: This is some document content." in result
    
    # Test document with missing page and chunk metadata
    doc_missing = Document(
        page_content="Simple text without page/chunk.",
        metadata={"filename": "doc.txt"}
    )
    result_missing = format_context([(doc_missing, 0.85)])
    assert "[Source 1]" in result_missing
    assert "Filename: doc.txt" in result_missing
    assert "Page:" not in result_missing
    assert "Chunk:" not in result_missing
    assert "Content: Simple text without page/chunk." in result_missing

def test_retrieval_order_is_preserved():
    """2. Retrieval order is preserved."""
    doc_first = Document(page_content="First document content.", metadata={"filename": "first.txt"})
    doc_second = Document(page_content="Second document content.", metadata={"filename": "second.txt"})
    
    results = [(doc_first, 0.99), (doc_second, 0.88)]
    context = format_context(results)
    
    first_idx = context.index("First document content.")
    second_idx = context.index("Second document content.")
    
    # Ensure doc_first appears before doc_second in the formatted context
    assert first_idx < second_idx
    assert "[Source 1]" in context
    assert "[Source 2]" in context
    assert context.index("[Source 1]") < context.index("[Source 2]")

def test_prompt_contains_system_instructions_context_question():
    """3. Prompt contains system instructions, context and question."""
    doc = Document(page_content="RAG is helpful.", metadata={"filename": "rag.txt"})
    question = "  What is RAG?  "
    
    prompt = build_rag_prompt(question, [(doc, 0.95)])
    assert isinstance(prompt, ChatPromptValue)
    
    messages = prompt.to_messages()
    assert len(messages) == 2
    
    system_msg = messages[0].content
    human_msg = messages[1].content
    
    # Verify System Instructions requirements
    assert "answer the user's question only using the retrieved context" in system_msg.lower() or "answer only using the retrieved context" in system_msg.lower() or "answer the user's question only" in system_msg.lower()
    assert "do not use any outside knowledge" in system_msg.lower() or "do not use outside knowledge" in system_msg.lower()
    assert "do not invent" in system_msg.lower()
    assert "cite" in system_msg.lower()
    assert "I could not find the answer in the uploaded documents." in system_msg
    
    # Verify Human Message contains stripped question and context
    assert "What is RAG?" in human_msg
    assert "  What is RAG?  " not in human_msg  # Verify question was stripped
    assert "RAG is helpful." in human_msg
    assert "[Source 1]" in human_msg

def test_empty_question_raises_value_error():
    """4. Empty question raises ValueError."""
    doc = Document(page_content="Some content.", metadata={})
    
    with pytest.raises(ValueError, match="Question cannot be empty"):
        build_rag_prompt("", [(doc, 0.95)])
        
    with pytest.raises(ValueError, match="Question cannot be empty or contain only whitespace"):
        build_rag_prompt("   ", [(doc, 0.95)])

def test_empty_search_results_uses_no_context_message():
    """5. Empty search results use the no-context message."""
    no_context_msg = "No relevant context was retrieved from the uploaded documents."
    
    # Verify format_context behavior with empty results
    assert format_context([]) == no_context_msg
    
    # Verify build_rag_prompt behavior with empty results
    prompt = build_rag_prompt("What is the answer?", [])
    human_msg = prompt.to_messages()[1].content
    assert no_context_msg in human_msg
