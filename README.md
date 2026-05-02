# DeepEval LLM evaluation sandbox (streaming RAG)

This project is a small, runnable **LLM evaluation** playground that treats AI outputs like QA assertions:
- Each metric produces a **score**
- Each test asserts an explicit **threshold**
- A local HTML dashboard summarizes the run and explains what each metric means

## What’s inside

- `sample_rag_app.py`: a deterministic, hardcoded RAG simulation over a streaming catalog
- `tests/llm_evals/test_basic_metrics.py`: DeepEval metrics (faithfulness, answer relevancy, context precision)
- `tests/conftest.py`: pytest hook that generates `reports/llm_eval_dashboard.html` after each run
- `data/sample_dataset.json`: sample prompts/goldens you can grow into a real dataset

## Setup

```bash
cd /path/to/LLMEvalulationProject
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

DeepEval’s built-in metrics use **LLM-as-judge** (commonly OpenAI). Set a key for metric tests:

```bash
export OPENAI_API_KEY="sk-..."
```

## Run tests + dashboard

```bash
pytest tests/llm_evals/ -v
```

At the end of the run, pytest prints a **`file:///...`** link. Open it in your browser:
- `reports/llm_eval_dashboard.html` (human-readable)
- `reports/llm_eval_latest.json` (machine-readable)

Optional: auto-open the dashboard when the run finishes:

```bash
LLM_EVAL_OPEN_BROWSER=1 pytest tests/llm_evals/ -v
```

## Run the demo RAG app

```bash
python sample_rag_app.py
```
