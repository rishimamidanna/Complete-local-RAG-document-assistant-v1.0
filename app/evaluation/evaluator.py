"""
Evaluator module for local RAG system.
Implements deterministic local RAG evaluation based on retrieval success,
expected keywords, citation format, and fallback correctness.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document

from app.config import DEFAULT_TOP_K
from app.rag_pipeline import answer_question, RAGResponse


@dataclass(frozen=True)
class EvaluationCase:
    """Represents a single test case for evaluation."""
    question: str
    expected_filename: str | None
    expected_keywords: tuple[str, ...]
    expect_fallback: bool = False


@dataclass(frozen=True)
class EvaluationResult:
    """Represents the evaluation results for a single test case."""
    question: str
    retrieval_passed: bool
    keywords_passed: bool
    citation_passed: bool
    fallback_passed: bool
    passed: bool
    answer: str


@dataclass(frozen=True)
class EvaluationSummary:
    """Represents the aggregated summary of all evaluated cases."""
    total_cases: int
    passed_cases: int
    retrieval_accuracy: float | None
    keyword_accuracy: float | None
    citation_accuracy: float | None
    fallback_accuracy: float | None
    overall_accuracy: float
    results: tuple[EvaluationResult, ...]


def load_evaluation_cases(file_path: str | Path) -> list[EvaluationCase]:
    """
    Reads a JSON array of evaluation cases from a file.

    Args:
        file_path: Path to the JSON file containing evaluation cases.

    Returns:
        List of parsed and validated EvaluationCase instances.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If JSON is invalid, the array is empty, questions are blank,
            keywords are invalid, or field types are invalid.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation cases file not found: {file_path}")

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON format: {e}") from e

    if not isinstance(data, list):
        raise ValueError("Evaluation cases must be a JSON array (list).")

    if len(data) == 0:
        raise ValueError("Evaluation cases array cannot be empty.")

    cases = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Case at index {idx} must be a JSON object (dict).")

        # Validate question
        if "question" not in item:
            raise ValueError(f"Case at index {idx} is missing the required 'question' field.")
        question = item["question"]
        if not isinstance(question, str):
            raise ValueError(f"Case at index {idx} 'question' field must be a string.")
        stripped_question = question.strip()
        if not stripped_question:
            raise ValueError(f"Case at index {idx} 'question' field cannot be blank.")

        # Validate expected_filename
        expected_filename = item.get("expected_filename")
        if expected_filename is not None:
            if not isinstance(expected_filename, str):
                raise ValueError(f"Case at index {idx} 'expected_filename' must be a string or null.")
            expected_filename = expected_filename.strip()

        # Validate expected_keywords
        if "expected_keywords" not in item:
            raise ValueError(f"Case at index {idx} is missing the required 'expected_keywords' field.")
        expected_keywords = item["expected_keywords"]
        if not isinstance(expected_keywords, (list, tuple)):
            raise ValueError(f"Case at index {idx} 'expected_keywords' must be a list/tuple of strings.")

        cleaned_keywords = []
        for kw_idx, kw in enumerate(expected_keywords):
            if not isinstance(kw, str):
                raise ValueError(
                    f"Keyword at index {kw_idx} in case at index {idx} must be a string."
                )
            cleaned_keywords.append(kw.strip())

        # Validate expect_fallback
        expect_fallback = item.get("expect_fallback", False)
        # Ensure expect_fallback is strictly a bool and not another type
        if not isinstance(expect_fallback, bool):
            raise ValueError(f"Case at index {idx} 'expect_fallback' must be a boolean.")

        cases.append(
            EvaluationCase(
                question=stripped_question,
                expected_filename=expected_filename,
                expected_keywords=tuple(cleaned_keywords),
                expect_fallback=expect_fallback,
            )
        )

    return cases


def evaluate_case(
    case: EvaluationCase,
    top_k: int = DEFAULT_TOP_K,
) -> EvaluationResult:
    """
    Evaluates a single EvaluationCase by running the RAG pipeline.

    Args:
        case: The EvaluationCase to execute and evaluate.
        top_k: Number of retrieved chunks passed to answer_question.

    Returns:
        EvaluationResult indicating which criteria passed and the raw answer.
    """
    # Call answer_question exactly once
    response = answer_question(case.question, top_k=top_k)

    # Retrieval check: Passes if expected_filename is None or
    # at least one retrieved source Document has matching metadata["filename"]
    retrieval_passed = False
    if case.expected_filename is None:
        retrieval_passed = True
    else:
        for doc, _ in response.sources:
            if doc.metadata.get("filename") == case.expected_filename:
                retrieval_passed = True
                break

    # Keyword check: Case-insensitive, all expected keywords must occur in answer
    keywords_passed = True
    answer_lower = response.answer.lower()
    for kw in case.expected_keywords:
        if kw.lower() not in answer_lower:
            keywords_passed = False
            break

    # Citation check:
    # For fallback cases, citation passes automatically.
    # For normal cases, citation passes if the answer contains [Source N]
    if case.expect_fallback:
        citation_passed = True
    else:
        citation_passed = bool(re.search(r"\[Source \d+\]", response.answer))

    # Fallback check:
    # Fallback passes when expect_fallback is False, or
    # the answer is exactly "I could not find the answer in the uploaded documents."
    if not case.expect_fallback:
        fallback_passed = True
    else:
        fallback_passed = (
            response.answer == "I could not find the answer in the uploaded documents."
        )

    # passed is true if all checks pass
    passed = retrieval_passed and keywords_passed and citation_passed and fallback_passed

    return EvaluationResult(
        question=case.question,
        retrieval_passed=retrieval_passed,
        keywords_passed=keywords_passed,
        citation_passed=citation_passed,
        fallback_passed=fallback_passed,
        passed=passed,
        answer=response.answer,
    )


def run_evaluation(
    cases: list[EvaluationCase],
    top_k: int = DEFAULT_TOP_K,
) -> EvaluationSummary:
    """
    Runs evaluation for a list of EvaluationCase instances.

    Args:
        cases: List of cases to evaluate.
        top_k: Number of retrieved chunks to use.

    Returns:
        EvaluationSummary containing accuracies and detailed results.

    Raises:
        ValueError: If cases is empty or top_k <= 0.
    """
    if not cases:
        raise ValueError("Evaluation cases list cannot be empty.")
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than 0. Got: {top_k}")

    results = []
    for case in cases:
        results.append(evaluate_case(case, top_k=top_k))

    total_cases = len(cases)
    passed_cases = sum(1 for r in results if r.passed)
    overall_accuracy = passed_cases / total_cases

    # Retrieval accuracy: applicable cases have expected_filename is not None
    retrieval_cases = [
        r for c, r in zip(cases, results) if c.expected_filename is not None
    ]
    retrieval_accuracy = (
        sum(1 for r in retrieval_cases if r.retrieval_passed) / len(retrieval_cases)
        if retrieval_cases
        else None
    )

    # Keyword accuracy: applicable cases have at least one expected keyword
    keyword_cases = [
        r for c, r in zip(cases, results) if c.expected_keywords
    ]
    keyword_accuracy = (
        sum(1 for r in keyword_cases if r.keywords_passed) / len(keyword_cases)
        if keyword_cases
        else None
    )

    # Citation accuracy: applicable cases are normal answer cases (expect_fallback is False)
    citation_cases = [
        r for c, r in zip(cases, results) if not c.expect_fallback
    ]
    citation_accuracy = (
        sum(1 for r in citation_cases if r.citation_passed) / len(citation_cases)
        if citation_cases
        else None
    )

    # Fallback accuracy: applicable cases are fallback cases (expect_fallback is True)
    fallback_cases = [
        r for c, r in zip(cases, results) if c.expect_fallback
    ]
    fallback_accuracy = (
        sum(1 for r in fallback_cases if r.fallback_passed) / len(fallback_cases)
        if fallback_cases
        else None
    )

    return EvaluationSummary(
        total_cases=total_cases,
        passed_cases=passed_cases,
        retrieval_accuracy=retrieval_accuracy,
        keyword_accuracy=keyword_accuracy,
        citation_accuracy=citation_accuracy,
        fallback_accuracy=fallback_accuracy,
        overall_accuracy=overall_accuracy,
        results=tuple(results),
    )
