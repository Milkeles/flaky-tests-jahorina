# Flaky-test evaluation dataset

`flaky_dataset.jsonl` holds 512 tests, 256 flaky and 256 not flaky, each with its test code, the project code it
exercises and a label from a published source or from the authors' reruns. The power analysis
(`power_analysis/`) asks for 442 independent cases; the extra 70 leave room for exclusions. It is the input of
`experiments/agentic_loop.py`:

```bash
uv run python experiments/agentic_loop.py claude claude-haiku-5-5 data/dataset/flaky_dataset.jsonl
uv run python experiments/agentic_loop.py local qwen2.5-coder:3b-instruct-q4_K_M data/dataset/flaky_dataset.jsonl --workers 1
```

JSON Lines rather than CSV because the code fields hold commas, quotes and newlines; pandas reads it with
`read_json(lines=True)`. Read it by splitting on `"\n"`: some code contains Unicode line separators that
`str.splitlines()` also splits on.

## Fields

Records are sorted Python first, then Java, each by `id`.

| Field | Content |
|---|---|
| `id` | Stable identifier: language, source, repository, class, test |
| `language` | `python` or `java` |
| `source_dataset` | Where the test and its label come from (see below) |
| `repo_url`, `commit_sha` | Repository and the exact commit the code was taken from |
| `test_file`, `test_name` | Location of the test |
| `test_code` | The test with what runs around it: imports, class fields and attributes, setup and teardown, fixtures it uses (conftest chain included), helpers it calls, module globals it reads |
| `code` | Project code the test reaches (Python: two calls deep; Java: types, implementations and superclasses it uses), grouped by file (`# path` or `// path` headers) |
| `related_tests` | Known polluters or state setters for order-dependent tests (authors' table only); kept out of the prompt |
| `is_flaky`, `category` | Label. `category` uses the loop's cause vocabulary, `none` for non-flaky and `unknown` for flaky tests whose source names no cause |
| `source_category` | The source's own label, verbatim |
| `label_evidence`, `label_origin` | Rerun counts, fix links or the source study behind the label |
| `cut_method` | `static`: code found by import and type resolution, without running the tests |
| `truncated` | Test or code side cut at 300 lines |
| `leak_markers` | Lines removed because they told the answer (retry decorators, comments mentioning flakiness) |
| `n_lines_test`, `n_lines_code` | Line counts after cleaning |
| `cluster` | `owner/name` of the repository, for clustered analysis |
| `license` | SPDX identifier of the repository's licence, `none` or `NOASSERTION` when GitHub lists none |

## Composition

| | Flaky | Not flaky |
|---|---|---|
| Python | 150 | 121 |
| Java | 106 | 135 |

| Cause | Python | Java |
|---|---|---|
| test order dependency | 117 | 21 |
| unknown (IDoFT NOD) | 33 | |
| async wait | | 20 |
| unordered collection | | 21 |
| concurrency | | 13 |
| time | | 9 |
| randomness | | 8 |
| other | | 6 |
| resource leak | | 5 |
| network | | 2 |
| floating point | | 1 |

| Source | Flaky | Not flaky | Label from |
|---|---|---|---|
| `flaky_tables.xlsx` (authors, 6 repositories) | 43 | 121 | 200 runs per test: default order and global shuffle, flaky tests re-checked with per-module shuffle |
| IDoFT `py-data.csv` (`lam2020idoft` in `paper_latex/refs.bib`) | 107 | | iDFlakies-style reruns [`lam2019idflakies`]; categories OD-Vic, OD-Brit, NIO, NOD |
| FlakyCat sheets [`akli2023flakycat`] | 104 | | Manual classification of developers' fixes; code from the fix commit's parent |
| FlakeBench [`rahman2025flakylens`] | 2 | 135 | Non-flaky tests passed 100 reruns |

The tests come from 194 repositories. The authors' six repositories contribute 20 to 33 tests each; every other
repository contributes at most 6 (at most 3 flaky and 3 not flaky; 18 repositories exceed 3). The cause-to-category rules and the judgement calls behind them are in
`label_mapping.md`.

## How it was built

```bash
uv sync --group dataset
uv run python -I data/scripts/select_candidates.py      # labelled candidates, oversampled, seed 20261130
uv run python -I data/scripts/extract_python.py data/raw/candidates/python_tables.jsonl data/raw/candidates/python_tables.extracted.jsonl
uv run python -I data/scripts/extract_python.py data/raw/candidates/python_idoft.jsonl data/raw/candidates/python_idoft.extracted.jsonl
uv run python -I data/scripts/extract_java.py data/raw/candidates/java_flaky.jsonl data/raw/candidates/java_flaky.extracted.jsonl
uv run python -I data/scripts/extract_java.py data/raw/candidates/java_stable.jsonl data/raw/candidates/java_stable.extracted.jsonl
uv run python -I data/scripts/build_dataset.py          # join, drop failures and duplicates, balance
uv run python -I data/scripts/validate.py               # schema, counts, leak check
```

Each repository is fetched at one commit without history into `data/raw/repos/` (not tracked). No test is
executed: Python code is found with `ast` and `jedi`, Java code with tree-sitter and import resolution. A
candidate is dropped when its test is missing at the commit, when nothing in the project is reached from it,
when FlakeBench's copy of the test differs from the one at the commit (similarity below 0.9), or when its test
code repeats one already kept. Non-flaky Java tests are then sampled down to balance the classes.

## Caveats

- Static extraction misses code reached only at run time: through HTTP calls to a server the test starts,
  reflection, dependency injection or dynamic dispatch. Tests reaching the project only that way were dropped,
  which under-represents integration-style tests.
- The code side is cut at 300 lines; 100 records hit the cap, mostly Java tests whose types
  resolve to large classes.
- Order-dependent tests dominate the Python half, because the authors' reruns and IDoFT find mostly that kind.
  Java supplies the other causes; network and floating-point tests are too few for per-cause conclusions.
- FlakyCat's own tests were found by searching commit messages for cause keywords, which may favour causes that
  are easy to name in a commit message.
- Non-flaky labels rest on 100 or 200 passing reruns, which bounds but does not exclude rare flakiness.
- Tests from the same repository are correlated; the power analysis assumes independence. Analyse with
  `cluster` (cluster-robust intervals or a mixed model) or cap tests per repository.
- All sources are public and may be in the evaluated models' training data.
- FlakyCat and FlakeBench repositories state no licence. The code itself carries each project's licence
  (`license` field); 37 records come from repositories with none, which matters if the dataset is published.
