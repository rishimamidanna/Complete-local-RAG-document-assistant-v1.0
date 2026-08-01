"""
Evaluation module for local RAG system.
"""

from app.evaluation.evaluator import (
    EvaluationCase,
    EvaluationResult,
    EvaluationSummary,
    load_evaluation_cases,
    evaluate_case,
    run_evaluation,
)

__all__ = [
    "EvaluationCase",
    "EvaluationResult",
    "EvaluationSummary",
    "load_evaluation_cases",
    "evaluate_case",
    "run_evaluation",
]
