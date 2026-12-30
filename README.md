# Large Language Model Classification of Flaky Tests Using Test Code and the Code Under Test

Hristo Tsenkov and Desislava Baeva, Department of Informatics and Information Technologies, University of Ruse
"Angel Kanchev", Bulgaria. Submitted to the IEEE International Symposium INFOTEH-JAHORINA 2027.

This repository holds the evaluation dataset, every model answer and the scripts behind the
reported numbers. The study asks whether large language models, given a test and the production code it reaches,
can tell whether the test is flaky and name the cause. Five models classified 512 tests from 194 open-source
repositories (256 flaky, 256 not flaky), each once with a single zero-shot prompt and once with a three-turn prompt
sequence. Their verdicts are compared with ten shuffled reruns of each test suite.

## Contents

| Path | What it holds |
|---|---|
| `data/dataset/` | The dataset (`flaky_dataset.jsonl`), its datasheet (`README.md`) and the mapping of source labels to causes (`label_mapping.md`) |
| `data/outputs.csv` | All 5,120 model answers: model, strategy, prompt hash, full conversation and timestamp |
| `data/usage.csv` | Tokens, time and cost per classification for a 30-test sample |
| `data/reruns/` | Outcomes of the ten shuffled reruns for Python (`runs.csv`) and Java (`java/runs.csv`) |
| `data/flaky_tables.xlsx` | The authors' 200-run results for six Python repositories |
| `data/scripts/` | Scripts that select, extract, build and validate the dataset |
| `experiments/agentic_loop.py` | Sends each test to a model in an isolated Docker sandbox and records the answer; holds both prompts |
| `experiments/data_analysis.py` | Hypothesis tests, repository bootstrap, Cohen's kappa and McNemar's test |
| `experiments/plot_results.py` | Figures in the paper |
| `experiments/rerun_baseline*.py` | The rerun baseline for Python and Java |
| `experiments/measure_usage.py` | The cost and time measurement |
| `experiments/*.ipynb` | Kaggle notebooks used for the Qwen3-Coder runs and part of the Java reruns |
| `power_analysis/` | The a priori power analysis based on a 12-test pilot |

## Models and runs

| Model | Client | Answers collected |
|---|---|---|
| `claude-haiku-5-5` | Claude Code 2.1.332 | 2026-12-01 |
| `claude-sonnet-5-5` | Claude Code 2.1.332 | 2026-12-01 to 2026-12-04 |
| `claude-opus-5-5` | Claude Code 2.1.332 | 2026-12-04 to 2026-12-06 |
| `gpt-6.1-sol` | Codex CLI 0.169.0 | 2026-12-03 to 2026-12-04 |
| `qwen3-coder:30b` | Ollama on two T4 GPUs (Kaggle) | 2026-12-06 |

Each conversation ran in a fresh container with no project repository and with tools disabled or limited to
reading. The clients' default sampling settings were used; no temperature or seed was set, so repeated runs may
give different answers. The exact prompts are in `experiments/agentic_loop.py`, and every answer in
`data/outputs.csv` carries the hash of the prompt that produced it.

## Reproducing the results

The project uses Python 3.12 and [uv](https://docs.astral.sh/uv/); `uv.lock` pins every dependency.

```bash
uv sync
cd experiments
uv run python data_analysis.py   # numbers in the Results section
uv run python plot_results.py    # figures, written to paper_latex/figures/
```

These two steps need only the files in this repository.

To collect new answers, build the sandbox image in `experiments/sandbox/` (the loop does this on first use), log in
to Claude Code or Codex on the host, and run, for example:

```bash
uv run python experiments/agentic_loop.py claude claude-haiku-5-5 data/dataset/flaky_dataset.jsonl --strategy zero-shot
uv run python experiments/agentic_loop.py local qwen3-coder:30b data/dataset/flaky_dataset.jsonl --strategy sequence --workers 1
```

The `local` provider expects an Ollama server on `localhost:11434`. Answers are appended to `data/outputs.csv`.

The dataset can be rebuilt with the commands in `data/dataset/README.md`. The rerun baseline needs Docker. Its parsed outcomes are in `data/reruns/`; the raw logs are left out for size.

The scripts download code from third-party repositories. Their tests were run only in isolated environments:
Docker containers without network access or, for part of the Java reruns, Kaggle sessions.

## Data and licences

Every record in the dataset keeps the licence of the repository it comes from (`license` field). 37 records come
from repositories that state no licence. The labels come from IDoFT, FlakyCat, FlakeBench and the authors' own
reruns; see the datasheet for sources and caveats.

## Citation

```bibtex
@inproceedings{tsenkov2027flaky,
  author    = {Tsenkov, Hristo and Baeva, Desislava},
  title     = {Large Language Model Classification of Flaky Tests Using Test Code and the Code Under Test},
  booktitle = {Proceedings of the 26th International Symposium INFOTEH-JAHORINA},
  year      = {2027}
}
```
