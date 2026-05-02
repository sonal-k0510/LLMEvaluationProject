"""
Basic DeepEval metric checks for the simulated streaming RAG app.

Important QA-style constraints (from workspace rules):
- Every test asserts explicit numeric thresholds (no "assert truthy" on scores)
- Tests carry the required fields: input_prompt, actual_output, retrieval_context, expected_output
- Tests are tagged by metric type using @pytest.mark

Note: DeepEval's built-in metrics use an evaluator LLM (LLM-as-judge).
Set OPENAI_API_KEY before running to avoid skips.
"""

from __future__ import annotations

import os

import pytest
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from sample_rag_app import run_rag

# Default thresholds (mirrors .cursorrules)
FAITHFULNESS_THRESHOLD = 0.7
ANSWER_RELEVANCY_THRESHOLD = 0.8
CONTEXT_PRECISION_THRESHOLD = 0.75

# If you prefer OPEN_AI_API_KEY, map it to the name OpenAI/DeepEval actually reads.
if os.getenv("OPEN_AI_API_KEY") and not os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.environ["OPEN_AI_API_KEY"]

requires_evaluator_llm = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason=(
        "DeepEval metrics use LLM-as-judge; set OPENAI_API_KEY (or OPEN_AI_API_KEY) "
        "in the environment pytest inherits."
    ),
)


@pytest.fixture(scope="module")
def llm_test_case() -> dict[str, str | list[str] | LLMTestCase]:
    """
    Shared test case payload.

    We keep the raw fields around (QA-style) so failures can be diagnosed quickly
    without re-running the RAG app to see what changed.
    """
    rag = run_rag()

    # Explicitly name the fields required by the workspace rules.
    test_case_name = "streaming_basic_query_01"
    input_prompt = rag.input_prompt
    actual_output = rag.actual_output
    retrieval_context = rag.retrieval_context
    expected_output = rag.expected_output

    return {
        "test_case_name": test_case_name,
        "input_prompt": input_prompt,
        "actual_output": actual_output,
        "retrieval_context": retrieval_context,
        "expected_output": expected_output,
        "deepeval_case": LLMTestCase(
            input=input_prompt,
            actual_output=actual_output,
            retrieval_context=retrieval_context,
            expected_output=expected_output,
        ),
    }


@pytest.mark.smoke
def test_rag_shapes_required_fields(llm_test_case: dict[str, str | list[str] | LLMTestCase]) -> None:
    """
    Smoke test that never hits external APIs.

    This catches "broken plumbing" quickly (empty context, missing expected output)
    before you spend time/quota on judge evaluations.
    """
    assert llm_test_case["test_case_name"]
    assert str(llm_test_case["input_prompt"]).strip()
    assert str(llm_test_case["actual_output"]).strip()
    retrieval_context = llm_test_case["retrieval_context"]
    assert isinstance(retrieval_context, list) and retrieval_context
    assert all(str(c).strip() for c in retrieval_context)
    assert str(llm_test_case["expected_output"]).strip()


@pytest.mark.faithfulness
@requires_evaluator_llm
def test_faithfulness(llm_test_case: dict[str, str | list[str] | LLMTestCase]) -> None:
    """
    Faithfulness: Are the claims in actual_output supported by retrieval_context?

    QA mental model: assert "no hallucinated facts beyond retrieved evidence"
    with a numeric tolerance (threshold).
    """
    metric = FaithfulnessMetric(threshold=FAITHFULNESS_THRESHOLD, async_mode=False, include_reason=True)
    metric.measure(llm_test_case["deepeval_case"])  # type: ignore[arg-type]

    assert metric.score is not None
    assert metric.score >= FAITHFULNESS_THRESHOLD, (
        f"[faithfulness] score={metric.score:.3f} threshold={FAITHFULNESS_THRESHOLD}\n"
        f"reason: {metric.reason}"
    )


@pytest.mark.answer_relevancy
@requires_evaluator_llm
def test_answer_relevancy(llm_test_case: dict[str, str | list[str] | LLMTestCase]) -> None:
    """
    Answer relevancy: Does actual_output address the user's input_prompt?

    QA mental model: assert the "returned value satisfies the spec of the input",
    penalizing tangents even if they are true.
    """
    metric = AnswerRelevancyMetric(
        threshold=ANSWER_RELEVANCY_THRESHOLD, async_mode=False, include_reason=True
    )
    metric.measure(llm_test_case["deepeval_case"])  # type: ignore[arg-type]

    assert metric.score is not None
    assert metric.score >= ANSWER_RELEVANCY_THRESHOLD, (
        f"[answer_relevancy] score={metric.score:.3f} threshold={ANSWER_RELEVANCY_THRESHOLD}\n"
        f"reason: {metric.reason}"
    )


@pytest.mark.context_precision
@requires_evaluator_llm
def test_context_precision(llm_test_case: dict[str, str | list[str] | LLMTestCase]) -> None:
    """
    Context precision (DeepEval: ContextualPrecisionMetric):
    Are the most useful retrieval chunks ranked above less useful chunks?

    QA mental model: assert retrieval ranking quality vs an expected reference answer.
    """
    metric = ContextualPrecisionMetric(
        threshold=CONTEXT_PRECISION_THRESHOLD, async_mode=False, include_reason=True
    )
    metric.measure(llm_test_case["deepeval_case"])  # type: ignore[arg-type]

    assert metric.score is not None
    assert metric.score >= CONTEXT_PRECISION_THRESHOLD, (
        f"[context_precision] score={metric.score:.3f} threshold={CONTEXT_PRECISION_THRESHOLD}\n"
        f"reason: {metric.reason}"
    )
