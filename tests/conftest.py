"""
Pytest dashboard: writes an HTML report after each run and prints a file:// link.

Why this approach:
- Works offline as a local HTML file (no server)
- Captures pass/fail/skip + explanations in a predictable structure
"""

from __future__ import annotations

import html
import json
import os
import webbrowser
from collections.abc import Generator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
DASHBOARD_PATH = REPORTS_DIR / "llm_eval_dashboard.html"
DATA_PATH = REPORTS_DIR / "llm_eval_latest.json"

# What each metric means (shown on relevant cards).
METRIC_MEANINGS: dict[str, str] = {
    "test_faithfulness": (
        "Faithfulness checks whether factual claims in the answer are supported by the "
        "retrieved context (RAG grounding). It penalizes contradictions and unsupported "
        "details — think “no hallucinations vs evidence,” expressed as a score."
    ),
    "test_answer_relevancy": (
        "Answer relevancy measures how directly the answer addresses the user’s question. "
        "It penalizes true-but-off-topic tangents (QA mental model: output satisfies the spec)."
    ),
    "test_context_precision": (
        "Context precision evaluates retrieval ranking quality: chunks that support the "
        "expected answer should appear above irrelevant chunks, so the model sees signal early."
    ),
}

# What the test is checking (distinct from what the metric means).
TEST_GUIDE: dict[str, str] = {
    "test_rag_shapes_required_fields": (
        "Smoke check: verifies the simulated RAG returns all required fields and none are empty."
    ),
    "test_faithfulness": "DeepEval metric test with explicit faithfulness threshold assertion.",
    "test_answer_relevancy": "DeepEval metric test with explicit answer relevancy threshold assertion.",
    "test_context_precision": "DeepEval metric test with explicit context precision threshold assertion.",
}


@dataclass
class DashboardRow:
    nodeid: str
    test_name: str
    outcome: str
    duration_s: float
    what_this_test_checks: str
    what_the_metric_means: str
    why: str


_ROWS: list[DashboardRow] = []
_RECORDED: set[str] = set()
_DASHBOARD_URI: str | None = None


def pytest_sessionstart(session: pytest.Session) -> None:
    _ROWS.clear()
    _RECORDED.clear()


def _short_name(nodeid: str) -> str:
    return nodeid.split("::")[-1] if "::" in nodeid else nodeid


def _skip_reason(rep: pytest.TestReport) -> str:
    x = rep.longrepr
    if isinstance(x, tuple) and len(x) >= 3:
        text = str(x[2])
    else:
        text = str(x)
    if text.startswith("Skipped: "):
        return text[len("Skipped: ") :].lstrip()
    return text


def _why(rep: pytest.TestReport, test_name: str) -> str:
    if rep.passed:
        return "Passed all assertions for this test."
    if rep.failed:
        text = str(rep.longrepr)
        return text[:12000] + ("\n… (truncated)" if len(text) > 12000 else "")
    if rep.skipped:
        return f"Skipped: {_skip_reason(rep)}"
    return f"Outcome: {rep.outcome}"


def _append(rep: pytest.TestReport) -> None:
    nodeid = rep.nodeid
    test_name = _short_name(nodeid)
    _ROWS.append(
        DashboardRow(
            nodeid=nodeid,
            test_name=test_name,
            outcome=str(rep.outcome),
            duration_s=float(getattr(rep, "duration", 0.0) or 0.0),
            what_this_test_checks=TEST_GUIDE.get(test_name, "See the test implementation."),
            what_the_metric_means=METRIC_MEANINGS.get(test_name, ""),
            why=_why(rep, test_name),
        )
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, None]:
    outcome = yield
    rep = outcome.get_result()
    nodeid = rep.nodeid

    # Many skips happen during setup (e.g., missing OPENAI_API_KEY), so capture setup skips.
    if nodeid in _RECORDED:
        return
    if rep.when == "setup" and rep.skipped:
        _RECORDED.add(nodeid)
        _append(rep)
        return
    if rep.when != "call":
        return

    _RECORDED.add(nodeid)
    _append(rep)


def _render(rows: list[DashboardRow], generated_at: str, exitstatus: int) -> str:
    passed = sum(1 for r in rows if r.outcome == "passed")
    failed = sum(1 for r in rows if r.outcome == "failed")
    skipped = sum(1 for r in rows if r.outcome == "skipped")

    cards = []
    for r in rows:
        badge = {"passed": "pass", "failed": "fail", "skipped": "skip"}.get(r.outcome, "other")
        metric_block = ""
        if r.what_the_metric_means:
            metric_block = f"""
              <section class="metric">
                <h3>What this metric means</h3>
                <p>{html.escape(r.what_the_metric_means)}</p>
              </section>"""
        cards.append(
            f"""
            <article class="card outcome-{badge}">
              <header>
                <h2>{html.escape(r.test_name)}</h2>
                <span class="badge {badge}">{html.escape(r.outcome)}</span>
                <span class="dur">{r.duration_s:.2f}s</span>
              </header>
              <section class="guide">
                <h3>What this test checks</h3>
                <p>{html.escape(r.what_this_test_checks)}</p>
              </section>{metric_block}
              <section class="why">
                <h3>Why it {html.escape(r.outcome)}</h3>
                <pre>{html.escape(r.why)}</pre>
              </section>
            </article>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LLM eval dashboard</title>
  <style>
    :root {{
      --bg: #0f1419;
      --card: #1a2332;
      --text: #e7ecf3;
      --muted: #8b9cb3;
      --pass: #3ecf8e;
      --fail: #ff6b6b;
      --skip: #eac75f;
      --border: #2d3a4d;
      --metric: #5b8def;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: ui-sans-serif, system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 1.5rem;
      line-height: 1.5;
    }}
    h1 {{ font-size: 1.35rem; margin: 0 0 0.25rem; }}
    .meta {{ color: var(--muted); margin: 0 0 1rem; }}
    .summary {{ display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.25rem; }}
    .pill {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 0.35rem 0.85rem;
      font-size: 0.9rem;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.15rem;
      margin-bottom: 1rem;
    }}
    .card header {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.75rem;
      margin-bottom: 0.75rem;
    }}
    .card h2 {{ font-size: 1.05rem; margin: 0; flex: 1 1 auto; }}
    .badge {{
      font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em;
      padding: 0.2rem 0.5rem; border-radius: 4px; font-weight: 600;
    }}
    .badge.pass {{ background: rgba(62, 207, 142, 0.2); color: var(--pass); }}
    .badge.fail {{ background: rgba(255, 107, 107, 0.2); color: var(--fail); }}
    .badge.skip {{ background: rgba(234, 199, 95, 0.2); color: var(--skip); }}
    .dur {{ color: var(--muted); font-size: 0.85rem; }}
    .card h3 {{
      font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); margin: 0.5rem 0 0.35rem;
    }}
    section.metric {{
      border-left: 3px solid var(--metric);
      padding-left: 0.85rem;
      margin: 0.75rem 0;
    }}
    section.metric p {{ color: #c5d4e8; }}
    pre {{
      white-space: pre-wrap; word-break: break-word;
      background: #121a26; padding: 0.75rem; border-radius: 6px;
      font-size: 0.8rem; margin: 0; max-height: 28rem; overflow: auto;
      border: 1px solid var(--border);
    }}
    footer {{ color: var(--muted); font-size: 0.8rem; margin-top: 2rem; }}
  </style>
</head>
<body>
  <h1>LLM eval dashboard</h1>
  <p class="meta">Generated {html.escape(generated_at)} (UTC) — exitstatus {exitstatus}</p>
  <div class="summary">
    <span class="pill"><strong>Passed</strong> {passed}</span>
    <span class="pill"><strong>Failed</strong> {failed}</span>
    <span class="pill"><strong>Skipped</strong> {skipped}</span>
  </div>
  {''.join(cards)}
  <footer>
    Machine-readable copy: <code>{html.escape(DATA_PATH.name)}</code> (same folder as this HTML).
  </footer>
</body>
</html>
"""


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    global _DASHBOARD_URI
    _DASHBOARD_URI = None
    if not _ROWS:
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    DASHBOARD_PATH.write_text(_render(_ROWS, generated, exitstatus), encoding="utf-8")
    DATA_PATH.write_text(
        json.dumps(
            {"generated_at": generated, "exitstatus": exitstatus, "rows": [asdict(r) for r in _ROWS]},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _DASHBOARD_URI = DASHBOARD_PATH.as_uri()


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, exitstatus: int) -> None:
    if not _DASHBOARD_URI:
        return
    terminalreporter.write_sep("=", "LLM eval dashboard (open in browser)")
    terminalreporter.write_line(_DASHBOARD_URI)
    terminalreporter.write_sep("=")
    if os.getenv("LLM_EVAL_OPEN_BROWSER") == "1":
        webbrowser.open(_DASHBOARD_URI)
