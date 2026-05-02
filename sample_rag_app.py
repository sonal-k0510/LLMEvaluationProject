"""
Simulated RAG for a streaming platform (Netflix/Disney+/Prime-style).

This is intentionally deterministic and offline:
- "retrieve" returns hardcoded catalog/policy/trending snippets in a stable order
- "generate" produces a canned answer grounded in those snippets

The goal is to provide predictable inputs for DeepEval metrics (faithfulness, answer
relevancy, context precision) without needing a real vector DB.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Curated "knowledge base" snippets: catalog, policies, and trends/sentiment.
# In a real product these would be retrieved from an indexed store.
# ---------------------------------------------------------------------------

CHUNK_CATALOG = """\
Catalog snapshot:
- "Star Voyagers" (TV, Sci‑Fi, 3 seasons) — available for streaming now.
- "Quiet Harbor" (Movie, Drama, 2022) — available for streaming now.
- "Laugh Track" (TV, Comedy, 2 seasons) — available; Season 2 is newly added.
- "City Chefs Live" (Live channel) — live stream daily 6:00 PM–8:00 PM local time.
"""

CHUNK_POLICIES = """\
Platform policies:
- Content availability can vary by region due to licensing.
- Parental controls can restrict mature titles by profile setting.
- Downloading for offline viewing is supported for select titles.
"""

CHUNK_TRENDS = """\
Trends & sentiment (last 7 days):
- "Laugh Track" is trending #2; sentiment is mostly positive (light, bingeable).
- "Quiet Harbor" sentiment is mixed (slow pacing but strong performances).
"""

DEFAULT_QUESTION = (
    "What comedies are available right now, and is any comedy trending?"
)


@dataclass(frozen=True)
class RagResult:
    """
    One RAG turn, shaped to map cleanly to DeepEval's LLMTestCase fields.
    """

    input_prompt: str
    actual_output: str
    retrieval_context: list[str]
    expected_output: str


def retrieve(question: str) -> list[str]:
    """
    Fake retriever that returns snippets ordered by likely usefulness.

    This ordering is what ContextualPrecisionMetric will evaluate (are the best
    chunks near the top?). We keep it deterministic for stable eval runs.
    """
    q = question.lower()
    wants_trends = any(t in q for t in ("trend", "trending", "sentiment"))
    wants_catalog = any(t in q for t in ("available", "watch", "movie", "tv", "show", "comedy"))
    wants_policy = any(t in q for t in ("region", "licensing", "parental", "download"))

    chunks = []
    if wants_catalog:
        chunks.append(CHUNK_CATALOG)
    if wants_trends:
        chunks.append(CHUNK_TRENDS)
    if wants_policy:
        chunks.append(CHUNK_POLICIES)

    # Default: provide all three, with catalog first (most queries need it).
    if not chunks:
        chunks = [CHUNK_CATALOG, CHUNK_TRENDS, CHUNK_POLICIES]

    return chunks


def generate(question: str, contexts: list[str]) -> str:
    """
    Deterministic "generator" that stays within the provided contexts.

    This is written to be obviously faithful: we only mention titles, schedules,
    and trend info that appears in the snippets.
    """
    _ = contexts
    q = question.lower()

    if "comedy" in q and any(t in q for t in ("trend", "trending", "sentiment")):
        return (
            "Available comedies include the TV series \"Laugh Track\" (2 seasons). "
            "In the last 7 days, \"Laugh Track\" is trending #2 with mostly positive sentiment."
        )

    if "live" in q or "stream" in q:
        return (
            "\"City Chefs Live\" is a live channel with a daily live stream from 6:00 PM–8:00 PM "
            "local time."
        )

    return (
        "Right now, the catalog includes \"Star Voyagers\" (TV, Sci‑Fi, 3 seasons), "
        "\"Quiet Harbor\" (Movie, Drama, 2022), and \"Laugh Track\" (TV, Comedy, 2 seasons)."
    )


def reference_answer(question: str) -> str:
    """
    Reference (expected) answer used by ContextualPrecisionMetric.

    This is not a "golden" full paragraph—it's a compact spec of what a correct
    answer should cover for the given question.
    """
    q = question.lower()
    if "comedy" in q and any(t in q for t in ("trend", "trending", "sentiment")):
        return (
            "Mention \"Laugh Track\" as an available comedy and note it is trending #2 with "
            "mostly positive sentiment."
        )
    if "live" in q:
        return "Mention \"City Chefs Live\" and its daily 6:00 PM–8:00 PM live stream window."
    return "Summarize available titles from the catalog snapshot."


def run_rag(question: str | None = None) -> RagResult:
    """
    End-to-end simulated RAG pipeline: retrieve → generate → attach expected output.
    """
    q = question if question is not None else DEFAULT_QUESTION
    ctx = retrieve(q)
    actual = generate(q, ctx)
    expected = reference_answer(q)
    return RagResult(
        input_prompt=q,
        actual_output=actual,
        retrieval_context=ctx,
        expected_output=expected,
    )


if __name__ == "__main__":
    r = run_rag()
    print("Q:", r.input_prompt)
    print("A:", r.actual_output)
