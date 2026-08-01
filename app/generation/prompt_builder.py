from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompt_values import ChatPromptValue

def format_context(
    search_results: list[tuple[Document, float]],
) -> str:
    """
    Formats a list of retrieved documents and their relevance scores into a
    grounded context string for RAG.

    Args:
        search_results: A list of tuples containing Document objects and relevance scores.

    Returns:
        A formatted string of context blocks with source labels and metadata.
    """
    if not search_results:
        return "No relevant context was retrieved from the uploaded documents."
        
    formatted_blocks = []
    for idx, (doc, _) in enumerate(search_results, start=1):
        metadata_lines = []
        
        # Filename metadata
        filename = doc.metadata.get("filename")
        if filename:
            metadata_lines.append(f"Filename: {filename}")
            
        # Page number metadata (if present)
        page_number = doc.metadata.get("page_number")
        if page_number is not None:
            metadata_lines.append(f"Page: {page_number}")
            
        # Chunk number metadata (if present)
        chunk_number = doc.metadata.get("chunk_number")
        if chunk_number is not None:
            metadata_lines.append(f"Chunk: {chunk_number}")
            
        metadata_str = "\n".join(metadata_lines)
        
        # Construct context block
        block = f"[Source {idx}]\n"
        if metadata_str:
            block += f"{metadata_str}\n"
        block += f"Content: {doc.page_content}"
        
        formatted_blocks.append(block)
        
    return "\n\n".join(formatted_blocks)

def build_rag_prompt(
    question: str,
    search_results: list[tuple[Document, float]],
) -> ChatPromptValue:
    """
    Constructs a grounded RAG prompt from a question and search results.

    Args:
        question: The user's question.
        search_results: A list of tuples containing Document objects and relevance scores.

    Returns:
        A ChatPromptValue containing the formatted system and human messages.

    Raises:
        ValueError: If the question is empty or contains only whitespace.
    """
    if not question:
        raise ValueError("Question cannot be empty.")
        
    stripped_question = question.strip()
    if not stripped_question:
        raise ValueError("Question cannot be empty or contain only whitespace.")
        
    context_str = format_context(search_results)
    
    # Grounded system instructions enforcing no outside knowledge and correct citation
    system_instructions = (
        "You are a helpful assistant. Answer the user's question only using the retrieved context provided below. "
        "Do not use any outside knowledge, and do not invent or extrapolate any information. "
        "Cite the sources you use to support your answer using their source label, like [Source 1], [Source 2], etc. "
        "If the answer cannot be found in the retrieved context, respond exactly with: "
        "\"I could not find the answer in the uploaded documents.\""
    )
    
    human_template = (
        "Context:\n"
        "{context}\n\n"
        "Question: {question}"
    )
    
    template = ChatPromptTemplate.from_messages([
        ("system", system_instructions),
        ("human", human_template)
    ])
    
    return template.format_prompt(context=context_str, question=stripped_question)
