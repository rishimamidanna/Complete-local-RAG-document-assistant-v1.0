import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from langchain_core.documents import Document

from app.rag_pipeline import RAGResponse
from app.evaluation.evaluator import (
    EvaluationCase,
    EvaluationResult,
    EvaluationSummary,
    load_evaluation_cases,
    evaluate_case,
    run_evaluation,
)


def test_load_evaluation_cases_valid(tmp_path):
    """1. Valid JSON cases load correctly."""
    json_data = [
        {
            "question": " What is ChromaDB? ",
            "expected_filename": " guide.pdf ",
            "expected_keywords": [" ChromaDB ", " vectors "],
            "expect_fallback": False
        },
        {
            "question": "Help me",
            "expected_filename": None,
            "expected_keywords": [],
            "expect_fallback": True
        }
    ]
    file_path = tmp_path / "cases.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f)

    cases = load_evaluation_cases(file_path)
    assert len(cases) == 2

    # Case 0: check strip and conversion to tuple
    assert cases[0].question == "What is ChromaDB?"
    assert cases[0].expected_filename == "guide.pdf"
    assert cases[0].expected_keywords == ("ChromaDB", "vectors")
    assert cases[0].expect_fallback is False

    # Case 1: check None value and expect_fallback
    assert cases[1].question == "Help me"
    assert cases[1].expected_filename is None
    assert cases[1].expected_keywords == ()
    assert cases[1].expect_fallback is True


def test_load_evaluation_cases_errors(tmp_path):
    """2. Missing, invalid and empty datasets raise clear errors."""
    # 2a. Missing file
    non_existent = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_evaluation_cases(non_existent)

    # 2b. Invalid JSON
    invalid_json_file = tmp_path / "invalid.json"
    invalid_json_file.write_text("invalid json content", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_evaluation_cases(invalid_json_file)

    # 2c. Empty array
    empty_array_file = tmp_path / "empty.json"
    empty_array_file.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be empty"):
        load_evaluation_cases(empty_array_file)

    # 2d. Root not list
    root_dict_file = tmp_path / "root_dict.json"
    root_dict_file.write_text('{"question": "test"}', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON array"):
        load_evaluation_cases(root_dict_file)

    # 2e. Missing question
    missing_q_file = tmp_path / "missing_q.json"
    json.dump([{"expected_keywords": []}], missing_q_file.open("w"))
    with pytest.raises(ValueError, match="missing the required 'question'"):
        load_evaluation_cases(missing_q_file)

    # 2f. Blank question
    blank_q_file = tmp_path / "blank_q.json"
    json.dump([{"question": "   ", "expected_keywords": []}], blank_q_file.open("w"))
    with pytest.raises(ValueError, match="cannot be blank"):
        load_evaluation_cases(blank_q_file)

    # 2g. Invalid field types: expected_keywords not list
    invalid_kw_type_file = tmp_path / "invalid_kw_type.json"
    json.dump([{"question": "q", "expected_keywords": "not_a_list"}], invalid_kw_type_file.open("w"))
    with pytest.raises(ValueError, match="expected_keywords' must be a list"):
        load_evaluation_cases(invalid_kw_type_file)

    # 2h. Invalid field types: expect_fallback not bool
    invalid_fallback_type_file = tmp_path / "invalid_fallback_type.json"
    json.dump([{"question": "q", "expected_keywords": [], "expect_fallback": "string"}], invalid_fallback_type_file.open("w"))
    with pytest.raises(ValueError, match="expect_fallback' must be a boolean"):
        load_evaluation_cases(invalid_fallback_type_file)


@patch("app.evaluation.evaluator.answer_question")
def test_evaluate_case_passing(mock_answer):
    """3. Expected source and keywords produce a passing result."""
    # Setup mock pipeline response
    mock_doc = Document(page_content="ChromaDB utilizes high-dimensional vectors.", metadata={"filename": "guide.pdf"})
    mock_answer.return_value = RAGResponse(
        answer="ChromaDB uses vectors to store embeddings. [Source 1]",
        sources=[(mock_doc, 0.95)]
    )

    case = EvaluationCase(
        question="Tell me about ChromaDB vectors.",
        expected_filename="guide.pdf",
        expected_keywords=("ChromaDB", "vectors"),
        expect_fallback=False
    )

    result = evaluate_case(case)

    # Assert correct parameters were passed to pipeline
    mock_answer.assert_called_once_with("Tell me about ChromaDB vectors.", top_k=4)

    # Assert evaluation results
    assert result.retrieval_passed is True
    assert result.keywords_passed is True
    assert result.citation_passed is True
    assert result.fallback_passed is True
    assert result.passed is True
    assert result.answer == "ChromaDB uses vectors to store embeddings. [Source 1]"


@patch("app.evaluation.evaluator.answer_question")
def test_evaluate_case_failing(mock_answer):
    """4. Missing source or expected keyword produces failure."""
    # Case 4a: Missing source document
    mock_doc_wrong = Document(page_content="Wrong document content", metadata={"filename": "wrong.pdf"})
    mock_answer.return_value = RAGResponse(
        answer="ChromaDB uses vectors to store embeddings. [Source 1]",
        sources=[(mock_doc_wrong, 0.95)]
    )

    case_source_fail = EvaluationCase(
        question="Tell me about ChromaDB.",
        expected_filename="guide.pdf",
        expected_keywords=("ChromaDB", "vectors"),
        expect_fallback=False
    )

    result_source_fail = evaluate_case(case_source_fail)
    assert result_source_fail.retrieval_passed is False
    assert result_source_fail.keywords_passed is True
    assert result_source_fail.passed is False

    mock_answer.reset_mock()

    # Case 4b: Missing keyword (case-insensitive check failure)
    mock_doc_correct = Document(page_content="ChromaDB is cool.", metadata={"filename": "guide.pdf"})
    mock_answer.return_value = RAGResponse(
        answer="ChromaDB is cool. [Source 1]",
        sources=[(mock_doc_correct, 0.95)]
    )

    case_keyword_fail = EvaluationCase(
        question="Tell me about ChromaDB.",
        expected_filename="guide.pdf",
        expected_keywords=("ChromaDB", "vectors"),
        expect_fallback=False
    )

    result_keyword_fail = evaluate_case(case_keyword_fail)
    assert result_keyword_fail.retrieval_passed is True
    assert result_keyword_fail.keywords_passed is False
    assert result_keyword_fail.passed is False


@patch("app.evaluation.evaluator.answer_question")
def test_evaluate_case_citation_and_fallback(mock_answer):
    """5. Citations and exact fallback response are evaluated correctly."""
    # 5a. Normal case with citation missing
    mock_doc = Document(page_content="ChromaDB uses vectors.", metadata={"filename": "guide.pdf"})
    mock_answer.return_value = RAGResponse(
        answer="ChromaDB uses vectors.",
        sources=[(mock_doc, 0.9)]
    )
    case_normal = EvaluationCase(
        question="Tell me about ChromaDB.",
        expected_filename="guide.pdf",
        expected_keywords=("ChromaDB",),
        expect_fallback=False
    )
    result_normal = evaluate_case(case_normal)
    assert result_normal.citation_passed is False
    assert result_normal.passed is False

    mock_answer.reset_mock()

    # 5b. Fallback case passing (exact message match)
    mock_answer.return_value = RAGResponse(
        answer="I could not find the answer in the uploaded documents.",
        sources=[]
    )
    case_fallback = EvaluationCase(
        question="Tell me about something else.",
        expected_filename=None,
        expected_keywords=(),
        expect_fallback=True
    )
    result_fallback = evaluate_case(case_fallback)
    assert result_fallback.citation_passed is True  # passes automatically
    assert result_fallback.fallback_passed is True
    assert result_fallback.passed is True

    mock_answer.reset_mock()

    # 5c. Fallback case failing due to message mismatch
    mock_answer.return_value = RAGResponse(
        answer="Sorry, I do not know.",
        sources=[]
    )
    result_fallback_fail = evaluate_case(case_fallback)
    assert result_fallback_fail.fallback_passed is False
    assert result_fallback_fail.passed is False


@patch("app.evaluation.evaluator.answer_question")
def test_run_evaluation_summary_and_order(mock_answer):
    """6. Summary metrics and case order are correct."""
    # Define answers for three distinct cases
    doc_guide = Document(page_content="Chroma", metadata={"filename": "guide.pdf"})
    doc_wrong = Document(page_content="Chroma", metadata={"filename": "wrong.pdf"})

    responses = [
        RAGResponse(answer="Chroma handles embeddings. [Source 1]", sources=[(doc_guide, 0.9)]),
        RAGResponse(answer="Chroma handles embeddings. [Source 1]", sources=[(doc_wrong, 0.9)]),
        RAGResponse(answer="I could not find the answer in the uploaded documents.", sources=[])
    ]
    mock_answer.side_effect = responses

    cases = [
        EvaluationCase(question="Q1", expected_filename="guide.pdf", expected_keywords=("chroma",), expect_fallback=False),
        EvaluationCase(question="Q2", expected_filename="guide.pdf", expected_keywords=("chroma",), expect_fallback=False),
        EvaluationCase(question="Q3", expected_filename=None, expected_keywords=(), expect_fallback=True)
    ]

    summary = run_evaluation(cases, top_k=4)

    # 1. Total/passed cases
    assert summary.total_cases == 3
    assert summary.passed_cases == 2
    
    # 2. Case order verify
    assert summary.results[0].question == "Q1"
    assert summary.results[0].passed is True
    assert summary.results[1].question == "Q2"
    assert summary.results[1].passed is False
    assert summary.results[2].question == "Q3"
    assert summary.results[2].passed is True

    # 3. Accuracy metrics
    assert summary.retrieval_accuracy == pytest.approx(0.5)
    assert summary.keyword_accuracy == pytest.approx(1.0)
    assert summary.citation_accuracy == pytest.approx(1.0)
    assert summary.fallback_accuracy == pytest.approx(1.0)
    assert summary.overall_accuracy == pytest.approx(2.0 / 3.0)

    # Reject empty case list
    with pytest.raises(ValueError, match="cannot be empty"):
        run_evaluation([])

    # Reject top_k <= 0
    with pytest.raises(ValueError, match="must be greater than 0"):
        run_evaluation(cases, top_k=0)
