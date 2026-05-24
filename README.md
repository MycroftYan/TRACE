# TRACE: Multi-Agent Fact-Checking with DAG Decomposition and Logical Graph Reasoning

A multi-agent fact-checking system for multi-hop claim verification. Claims are routed by complexity, decomposed into sub-claims via a symbolic DAG, and verified through BM25 retrieval, logical graph construction, and LLM reasoning.

## System Architecture

The pipeline has three processing paths determined by the **Governor** agent:

```
Brief:   Claim → Governor → Reasoner → verdict

Medium:  Claim → Governor → Structurer (≤2 sub-claims)
                → [Contextualizer → Retriever → Reasoner] × N → verdict

Complex: Claim → Governor → Structurer (DAG)
                → topological order:
                  for each sub-claim:
                    Contextualizer → Retriever → Grapher → Reasoner
                    (KnowledgeBase updated after each sub-claim)
                → aggregate → verdict
```

### Agent Responsibilities

| Agent | File | Role | Max Tokens |
|---|---|---|---|
| Governor | `src/agents/governor.py` | Classifies claim complexity (brief/medium/complex) | 512 |
| Structurer | `src/agents/structurer.py` | Decomposes claim into sub-claims with symbolic placeholders; builds DAG | 1024 |
| Contextualizer | `src/agents/contextualizer.py` | Rewrites sub-claims by substituting resolved symbols from KnowledgeBase | 512 |
| Retriever | `src/agents/retriever.py` | Generates BM25 queries and retrieves evidence (1–3 queries per sub-claim) | 256 |
| Grapher | `src/agents/grapher.py` | Builds a logical graph (Mermaid) from evidence via spaCy NER + LLM | 1024 |
| Reasoner | `src/agents/reasoner.py` | Produces verdict, reasoning, and symbol resolutions; updates KnowledgeBase | 1536 |
| EvidenceRanker | `src/agents/evidence_ranker.py` | Re-ranks evidence for HoverScore metric (not on verdict path) | 512 |

### Symbol Grounding

The Structurer introduces symbolic placeholders (e.g., `[director D1]`, `[university U1]`) when entity identity is unknown at decomposition time. The Contextualizer substitutes resolved values from the `KnowledgeBase` into downstream sub-claims. The Reasoner outputs `symbol_resolutions` that propagate knowledge to later sub-claims in the DAG.

## Project Structure

```
.
├── src/
│   ├── config.py              # All hyperparameters, API keys, ablation switches
│   ├── pipeline.py            # Core orchestration (process_claim)
│   ├── llm_client.py          # Rate-limited LLM wrapper (RPM/TPM sliding window)
│   ├── knowledge_base.py      # In-memory triple store + symbol map (cleared per claim)
│   ├── data_utils.py          # Dataset loading and label normalization
│   ├── evaluation.py          # Metrics: Macro F1, Accuracy, HoverScore, per-hop F1
│   ├── experiment_logger.py   # JSONL result logging and report generation
│   ├── retriever_utils.py     # PyseriniRetriever wrapper (BM25)
│   ├── run.py                 # Single-threaded entry point (used by scripts/)
│   └── agents/
│       ├── governor.py
│       ├── structurer.py
│       ├── contextualizer.py
│       ├── retriever.py
│       ├── grapher.py
│       ├── reasoner.py
│       └── evidence_ranker.py
├── scripts/
│   ├── run_pilot.sh           # Pilot run (small sample)
│   ├── run_main.sh            # Main experiments (HOVER open/gold, FEVEROUS)
│   └── run_ablation.sh        # Ablation experiments
├── batch_run.py               # Parallel entry point with stratified sampling and resume
├── view_detail.py             # Per-sample result inspection tool
├── requirements.txt
└── README.md
```

## Installation

**Requirements**: Python 3.11, Java 11+ (required by PySerini/Lucene for BM25 indexing)

```bash
pip install -r requirements.txt

# Download spaCy model (used by Grapher for entity extraction)
python -m spacy download en_core_web_sm
```

> **Java**: Ensure `JAVA_HOME` is set and `java` is on `PATH`. PySerini uses Lucene under the hood for BM25 retrieval.

## Configuration

Edit `src/config.py` before running:

### 1. API Key

```python
# Primary: Alibaba DashScope (Qwen)
USE_GETGOAPI = False
DASHSCOPE_API_KEY = "YOUR_DASHSCOPE_API_KEY"
DASHSCOPE_MODEL = "qwen-plus"

# Alternative: any OpenAI-compatible API
USE_GETGOAPI = True
GETGOAPI_API_KEY = "YOUR_API_KEY"
GETGOAPI_BASE_URL = "https://your-api-endpoint/v1"
GETGOAPI_MODEL = "gpt-4o"
```

### 2. Data Paths

```python
HOVER_INDEX_PATH = "./data/HOVER/corpus/index"
FEVEROUS_INDEX_PATH = "./data/FEVEROUS/corpus/index"
```

### 3. Ablation Switches

```python
DAG_MODE = "dag"       # "dag" | "flat" | "none"
USE_LOGIC_GRAPH = True  # False = Reasoner receives raw evidence directly
```

## Data Preparation

Place datasets under `./data/`:

```
data/
├── HOVER/
│   ├── hover_train_release_v1.1.json
│   ├── hover_dev_release_v1.1.json
│   └── corpus/index/          # BM25 index (PySerini Lucene format)
└── FEVEROUS/
    ├── feverous_train_challenges.json  (or equivalent split)
    ├── feverous_dev_challenges.json
    └── corpus/index/
```

HOVER is available at [HOVER GitHub](https://github.com/hover-nlp/hover). FEVEROUS is available at the [FEVEROUS shared task page](https://fever.ai/dataset/feverous.html). Build BM25 indices with PySerini's `JsonCollection` pipeline.

## Running Experiments

### Primary: `batch_run.py` (parallel, stratified sampling, resume)

```bash
# Sample run for development (stratified by label × hop count)
python batch_run.py -n 100 --dataset HOVER --split dev --mode open

# Full dataset
python batch_run.py --full --dataset HOVER --split dev --mode open

# Resume from a checkpoint
python batch_run.py --full --dataset HOVER --split dev --resume_path output/HOVER_open_dev_<timestamp>.jsonl
```

**All arguments:**

| Argument | Default | Description |
|:---|:---|:---|
| `--full` | off | Run on the full dataset instead of sampling |
| `-n` | 200 | Sample size (sampling mode only) |
| `--dataset` | HOVER | Dataset: `HOVER` \| `FEVEROUS` |
| `--split` | train | Split: `train` \| `dev` |
| `--mode` | open | Mode: `open` (BM25 retrieval) \| `gold` (provided evidence) |
| `--seed` | 42 | Random seed for stratified sampling |
| `--batch-size` | 50 | Claims per batch |
| `--resume_path` | — | Path to existing JSONL to resume from |

**Outputs:**
- `output/<tag>_<timestamp>.jsonl` — per-sample results
- `experiments/<timestamp>_<dataset>.json` — hyperparameter snapshot
- `experiments/<timestamp>_<dataset>_report.txt` — full evaluation report

Terminal output includes: Accuracy, Macro F1, per-hop F1 (2/3/4-hop), label×hop cross-table, label×complexity cross-table, and per-agent token usage.

### Result Inspection: `view_detail.py`

```bash
# Show all mispredicted samples
python view_detail.py output/xxx.jsonl --wrong-only

# Filter to complex-path errors only
python view_detail.py output/xxx.jsonl --wrong-only --complex-only

# Inspect a specific sample by index or UID
python view_detail.py output/xxx.jsonl --index 3
python view_detail.py output/xxx.jsonl --uid <uid>

# Save to file
python view_detail.py output/xxx.jsonl --wrong-only -o analysis.txt
```

### Reproducing Paper Experiments

```bash
# Main experiments (HOVER open, HOVER gold, FEVEROUS open)
bash scripts/run_main.sh

# Ablation experiments (no DAG, no logic graph, no both)
bash scripts/run_ablation.sh
```

The scripts use `src/run.py` (single-threaded). For large-scale runs with parallel workers, use `batch_run.py` directly.

## Output Format

Each line in the output JSONL contains the full per-claim trace:

```json
{
  "uid": "...",
  "claim": "...",
  "gold_label": "supports",
  "predicted_label": "supports",
  "mode": "open",
  "complexity": "complex",
  "subclaims": [...],
  "subclaim_results": [
    {
      "rewritten_text": "...",
      "evidence": [...],
      "logic_graph": "...",
      "verdict": "SUPPORTED",
      "reasoning": "...",
      "symbol_resolutions": [...]
    }
  ],
  "all_evidence": [...],
  "token_usage": {"governor": 312, "structurer": 748, ...}
}
```

## Evaluation Metrics

| Metric | Description |
|---|---|
| Macro F1 | Macro-averaged F1 over SUPPORTED / NOT_SUPPORTED |
| Accuracy | Overall classification accuracy |
| HoverScore | MRR of gold evidence documents at top-10 (open mode only) |
| Per-hop F1 | F1 broken down by evidence hop count (2 / 3 / 4) |
| Token Usage | Per-agent token consumption |

## Ablation Experiments

Three ablation conditions are controlled via `src/config.py`:

| Condition | Setting |
|---|---|
| Full system | `DAG_MODE = "dag"`, `USE_LOGIC_GRAPH = True` |
| No DAG dependency | `DAG_MODE = "flat"` |
| No logic graph | `USE_LOGIC_GRAPH = False` |
| No decomposition | `DAG_MODE = "none"` |

## Troubleshooting

**spaCy model not found**
```bash
python -m spacy download en_core_web_sm
```

**Java not found (PySerini)**
Set `JAVA_HOME` to a Java 11+ installation and ensure `java` is on `PATH`.

**Index path error**
Verify `HOVER_INDEX_PATH` and `FEVEROUS_INDEX_PATH` in `src/config.py` point to valid PySerini Lucene indices.

**API errors**
Check your API key in `src/config.py`, verify network access to the API endpoint, and inspect `fact_checking.log` for detailed error traces.

## Development Notes

Each agent's prompt is defined in its `_build_prompt()` method. Few-shot examples and instructions are the primary levers for accuracy improvement. To add a new agent: implement a class with a `run()` method in `src/agents/`, register it in `src/agents/__init__.py`, and integrate it into `src/pipeline.py`.
