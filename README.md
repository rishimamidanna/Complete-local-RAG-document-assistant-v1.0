# Rishi RAG Document Assistant

Rishi RAG Document Assistant is a fully local, privacy-focused Retrieval-Augmented Generation (RAG) system. It allows users to upload private documents (PDFs, DOCXs, TXTs), parse and index them in a local persistent vector database, and ask questions through a sleek Streamlit web interface. All processing—from text embedding to answer generation—runs completely on your local machine, ensuring absolute privacy.

---

## 1. Project Overview

The Rishi RAG Document Assistant acts as a private, intelligent search and synthesis layer over your personal or enterprise documents. By integrating a local document ingestion pipeline with a vector store and a locally run large language model (LLM), this application provides highly grounded answers with precise source citations without sending any data to external cloud services.

---

## 2. Key Features

- **100% Local and Private**: Zero external API calls, cloud dependencies, or telemetry.
- **Persistent Semantic Vector Store**: Uses ChromaDB to save embedded document chunks across application restarts.
- **Dynamic Document Syncing**: Automatically monitors local upload folders, updates modified files, and removes deleted records from the index.
- **Granular Document Control**: Stored documents can be inspected and deleted directly from the user interface.
- **Relevance Filtering**: Computes cosine similarity scores and filters out low-relevance chunks to prevent context pollution.
- **Source Citations**: Injects traceable source citations (e.g., `[Source 1]`) matching the exact document chunk retrieved.
- **Session-Based Query History**: Displays past questions and model responses in a convenient display history during the active session.
- **Local Deterministic Evaluation**: A custom-built testing harness to verify retrieval, keyword matching, citation formatting, and fallback responses under test datasets.

---

## 3. Architecture

The system is split into four primary layers, as illustrated in the following workflow:

```mermaid
graph TD
    User([User]) -->|Upload / Manage| UI[Streamlit UI]
    User -->|Ask Question| UI
    
    subgraph Ingestion Layer
        Loader[Document Loader] -->|Text Extraction| Chunker[Recursive Chunker]
        Chunker -->|Passages| VectorDB[(ChromaDB Persistent Store)]
    end
    
    subgraph Retrieval Layer
        Search[Semantic Searcher] -->|Query Embedding| VectorDB
        VectorDB -->|Relevance Filter| Context[Context Builder]
    end

    subgraph Generation Layer
        Context -->|Context Prompt| LLMClient[Local LLM Client]
        LLMClient <-->|OpenAI API Protocol| LMStudio[LM Studio Server]
    end

    UI -->|Triggers| Loader
    UI -->|Queries| Search
    LLMClient -->|Grounded Answer| UI
```

---

## 4. Technology Stack

- **Core Logic & Orchestration**: Python 3.10+, LangChain (`langchain-core`, `langchain-text-splitters`)
- **Frontend / Interface**: Streamlit
- **Vector Database**: ChromaDB (integrated via `langchain-chroma`)
- **Embeddings**: HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`) running on local CPU
- **Local LLM Engine**: LM Studio (serving OpenAI-compatible endpoints)
- **Document Processing**: `pypdf` (for PDF files), `python-docx` (for Word documents)
- **Testing Suite**: `pytest`

---

## 5. Supported Document Formats

- **Portable Document Format (`.pdf`)**: Parsed page-by-page using `pypdf`.
- **Word Documents (`.docx`)**: Parsed paragraph-by-paragraph using `python-docx`.
- **Plain Text (`.txt`)**: Read directly using UTF-8 encoding.

---

## 6. Project Structure

```
Rishi-RAG project/
├── app/
│   ├── __init__.py               # App package initialization
│   ├── config.py                 # Core configuration variables and validation
│   ├── logging_config.py         # Standardized logging setup
│   ├── rag_pipeline.py           # Orchestrates search and local generation
│   ├── evaluation/               # Deterministic local RAG evaluation framework
│   │   ├── __init__.py
│   │   └── evaluator.py
│   ├── generation/               # Handles LLM interfacing and prompt construction
│   │   ├── __init__.py
│   │   ├── llm_client.py
│   │   └── prompt_builder.py
│   ├── ingestion/                # Document reading, chunking, and sync pipeline
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── loader.py
│   │   └── pipeline.py
│   ├── retrieval/                # Document indexing and semantic search
│   │   ├── __init__.py
│   │   ├── document_manager.py
│   │   ├── search.py
│   │   └── vector_store.py
│   └── ui/                       # Streamlit interface components
│       ├── __init__.py
│       ├── document_management.py
│       └── query.py
├── data/
│   └── uploads/                  # Uploaded files directory
├── models/
│   └── embeddings/               # Local cache for Sentence Transformer weights
├── tests/                        # pytest test suites
│   ├── __init__.py
│   ├── test_chunker.py
│   ├── test_config.py
│   ├── test_evaluator.py
│   ├── test_llm_client.py
│   └── ... (other tests)
├── vector_db/                    # Local ChromaDB files
├── run.py                        # Entrypoint script for the UI
├── requirements.txt              # Project dependencies list
└── README.md                     # Project documentation
```

---

## 7. Prerequisites

1. **Python 3.10 or higher** installed on your system.
2. **LM Studio** installed and configured.

---

## 8. Installation

1. Clone or navigate to your project directory:
   ```bash
   cd "/Users/rishi/Rishi-RAG project"
   ```

2. Create a virtual environment:
   ```bash
   python3 -m venv .venv
   ```

3. Activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```

4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 9. LM Studio Setup

To enable local inference:
1. Open **LM Studio**.
2. Search for and download your preferred model (e.g., `Qwen2.5-Coder-7B-Instruct` or similar).
3. Navigate to the **Local Server** tab on the left navigation bar (icon with a double-ended arrow).
4. Select the downloaded model from the dropdown at the top.
5. Set the Port to `1234` and click **Start Server**.
6. The server will launch a local endpoint at `http://localhost:1234/v1` which is compatible with the OpenAI API format.

---

## 10. Running the Application

Ensure your virtual environment is active and run:
```bash
streamlit run run.py
```
This will start a local server and print a URL (usually `http://localhost:8501`). Open this URL in your web browser to access the document assistant dashboard.

---

## 11. Running Tests

To verify that the application components are behaving correctly:

- **Run the full test suite**:
  ```bash
  .venv/bin/pytest
  ```

- **Run only configuration validation tests**:
  ```bash
  .venv/bin/pytest tests/test_config.py
  ```

- **Run only evaluation framework tests**:
  ```bash
  .venv/bin/pytest tests/test_evaluator.py
  ```

---

## 12. Configuration

Key variables can be modified directly in [app/config.py](file:///Users/rishi/Rishi-RAG%20project/app/config.py):

| Variable Name | Default Value | Description |
| :--- | :--- | :--- |
| `CHUNK_SIZE` | `500` | Maximum character length of each document slice. |
| `CHUNK_OVERLAP` | `50` | Characters shared between adjacent slices to preserve context boundaries. |
| `DEFAULT_TOP_K` | `4` | Number of document chunks retrieved for each query. |
| `MIN_RELEVANCE_SCORE` | `0.35` | Minimum cosine similarity score required for retrieved chunks. |
| `LM_STUDIO_BASE_URL` | `"http://localhost:1234/v1"` | Port address for the local LLM host. |
| `LM_STUDIO_MODEL_NAME` | `"qwen3-coder..."` | Name identifier for the model running in LM Studio. |

The application automatically validates these settings on startup by executing `validate_configuration()`, raising clear `ValueError` exceptions if values fall outside acceptable parameters.

---

## 13. RAG Workflow

The application executes the following workflow for each user query:

1. **Query Embedding**: The user query is converted into a 384-dimensional dense vector using the local `all-MiniLM-L6-v2` model.
2. **Semantic Retrieve**: ChromaDB queries the collection for the closest document chunks using cosine distance.
3. **Threshold Filter**: Retrieved chunks scoring below `MIN_RELEVANCE_SCORE` are discarded.
4. **Context Construction**: Surviving chunks are formatted into numbered blocks (e.g., `[Source 1]`, `[Source 2]`) and combined with the user's question.
5. **Model Generation**: The context-heavy prompt is forwarded to LM Studio. The local LLM synthesizes a response, citing the source numbers directly. If no chunks survive the threshold, the system returns a standard fallback response: *"I could not find the answer in the uploaded documents."*

---

## 14. Evaluation Framework

To measure the RAG pipeline's quality over time, a local evaluation suite can be run on test datasets:

- **Accuracy Metrics**:
  - **Retrieval Accuracy**: Measures if the expected document was retrieved.
  - **Keyword Accuracy**: Evaluates if designated essential terms are contained in the answer (case-insensitive).
  - **Citation Accuracy**: Validates if normal responses contain structured citations.
  - **Fallback Accuracy**: Confirms that questions outside the context correctly return the standard fallback string.
- **Run Evaluation**: Load cases from a JSON file and run them using `run_evaluation(cases)` to receive an aggregated `EvaluationSummary`.

---

## 15. Privacy and Local Operation

The Rishi RAG Document Assistant guarantees document privacy:
- **No Cloud Services**: The embedding model is running on your local device.
- **Local Persistence**: Vector database indices reside entirely in the `./vector_db` folder.
- **No Remote Telemetry**: Zero network requests are dispatched out of the local network interface during text ingestion or generation.

---

## 16. Limitations

- **Hardware Dependence**: Generation speeds and responsiveness depend heavily on the local GPU/CPU running LM Studio.
- **Single-model Context**: Complex queries may require larger context window support depending on the model chosen in LM Studio.
- **Deterministic Keyword Checking**: The evaluation keyword checks look for exact substrings and do not evaluate semantic synonyms.

---

## 17. Future Improvements

- **Hybrid Search**: Combine dense vector retrieval with classic BM25 keyword matching.
- **Reranking**: Integrate a local cross-encoder model to re-rank the retrieved chunks before prompt generation.
- **Custom System Prompts**: Enable users to tune system instruction formats via the Streamlit UI.

---

## 18. Resume / Interview Summary

The Rishi RAG Document Assistant is an excellent showcase of engineering a complete, production-grade LLM application. Key takeaways for discussions include:
- **TDD and Architectural Quality**: Built with high code coverage (~95 tests) ensuring separation of concerns between ingestion, UI, search, and generation.
- **Deterministic Quality Metrics**: Implemented a local evaluation engine to test and audit accuracy metrics without relying on costly, flaky, or non-deterministic API judges.
- **Self-Healing Indices**: Configured system level sync triggers that reconcile index states dynamically, resolving mismatch drift due to external file manipulations.
- **Config & Logging Sanity**: Ensured validation at the package level and consolidated logging interfaces to support debuggability in production.
