# LiteratureExplorer RAG Evaluation

This repository contains the code and results for evaluating the LiteratureExplorer RAG system.

## Directory structure

- `src/` - evaluation scripts
- `data/test_set/` - the questions used for evaluation
- `data/raw_responses/` - cached responses from the LiteratureExplorer endpoint
- `data/results/` - Ragas scores and processed results
- `report/` - the final report

## Setup

1. Install Python 3.10 or newer.
2. Create a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies once they are added:
   ```powershell
   pip install -r requirements.txt
   ```
4. Make a `.env` file with the supplied API keys.

Never commit `.env` or API keys to Git.

## API usage

Keep endpoint requests limited and cache every response. The evaluation should use at most 2-3 requests in parallel and retry 429 or 502 responses only after waiting several seconds.

## Running the process

After configuring `.env` and installing dependencies:

```powershell
python src/run_evaluation.py --test-set data/test_set/test_set.csv --output-dir data/raw_responses --max-workers 2
python src/system_tests.py
python src/evaluate_outputs.py
```

The commands perform the following steps:

1. `run_evaluation.py` calls the LiteratureExplorer context and chat-completions routes, caches responses, and writes raw results to `data/raw_responses/responses.jsonl`.
2. `system_tests.py` checks HTTP success, malformed-request handling, context coverage, and latency. It writes `data/results/system_test_results.json`.
3. `evaluate_outputs.py` runs Ragas using the Lehmus GPT OSS 120B judge and the configured Lehmus embedding model, then writes `data/results/ragas_results.csv`.

The current test set contains 32 questions across factual, comparative, multi-hop, numerical, ambiguous, contradictory, and negative test types.

Do not rerun the endpoint collection unnecessarily. Responses are cached in `data/raw_responses/cache/`, and rerunning Ragas also requires university VPN access to Lehmus.
