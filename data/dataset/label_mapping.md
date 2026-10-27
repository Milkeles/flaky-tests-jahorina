# Source labels and cause mapping

The dataset's `category` uses the agentic loop's cause vocabulary: `async wait`, `concurrency`, `test order dependency`, `resource leak`, `network`, `time`, `io`, `randomness`, `floating point`, `unordered collection`, `other`, and `none` (`experiments/agentic_loop.py:24`). `unknown` is an additional dataset label for a flaky test whose source supplies no cause (`data/scripts/common.py:18`). Such tests enter only the binary flaky/non-flaky evaluation; exclude them from cause scoring because the loop cannot answer `unknown`. `other` denotes a supplied category outside the named causes; `none` requires `is_flaky=false`.

`cause_of` strips surrounding whitespace and lowercases the source label before applying `SOURCE_TO_CAUSE` (`data/scripts/common.py:25`, `data/scripts/common.py:71`). Keep the original value in `source_category`.

In the table, C, K and H denote `FlakyCat (collected)`, `FlakyCat (Costa et al.)` and `FlakyCat (Habchi et al.)`. Their labels come from `Dataset_informations.xlsx`, respectively `collected!F`, `Costa et al,!G` and `Habchi et al,!I`; the selector reads `category`, `Category` and `Categories \nfinal decision` (`data/scripts/select_candidates.py:180`). H requires `comment=ok`. F denotes `FlakeBench`, whose string labels come from `Flakicat_dataset_with_modules.csv` (`data/scripts/select_candidates.py:277`, `data/scripts/select_candidates.py:335`). The FlakyLens README describes a separate numeric-label representation; those numeric labels are not inputs to this selector (`data/raw/sources/FlakyLens_README.md:51`). Grouped spellings below are the union across the named sources.

| Source | Source label (verbatim) | Our cause | Rule/reason |
|---|---|---|---|
| C, K, H, F | `async wait`, `async wait `, `Async Wait`, `async Wait`, `Async wait` | `async wait` | Case and whitespace normalization. |
| C, K, H, F | `concurrency`, `Concurrency` | `concurrency` | Direct category. |
| C | `conccurency` | `concurrency` | Source spelling error. |
| C, K, F | `test order dependency`, `test order dependency `, `Test Order Dependency` | `test order dependency` | Direct category. |
| IDoFT; authors' selector alias | `OD`; `od` | `test order dependency` | IDoFT order dependency; `od` is also passed internally for authors' flaky rows. IDoFT `OD` is mapped but absent from the current sampling categories. |
| IDoFT; FlakyCat (iFixFlakies) | `OD-Vic` | `test order dependency` | Order-dependent victim. iFixFlakies uses `IfixFlakies!G` with `Comment=ok`; its cause is hard-coded (`data/scripts/select_candidates.py:258`). |
| IDoFT | `OD-Brit` | `test order dependency` | Order-dependent brittle test. |
| IDoFT | `NIO` | `test order dependency` | Coarsening of non-idempotent outcome; see judgement below. |
| K | `Resource Leak` | `resource leak` | Direct category. |
| C | `Ressource leak`, `ressource leak` | `resource leak` | Source spelling error. |
| C, K, H | `network`, `Network` | `network` | Direct category. |
| C, K, H, F | `time`, `Time` | `time` | Direct category. |
| C | `I/O` | `io` | Punctuation normalization via the `i/o` key. |
| H | `IO` | `io` | Case normalization; present in the workbook but currently fails H's eligibility filter. |
| Mapping alias only | `i_o` | `io` | Supported alias; not found in the selector's source label columns. |
| C, K | `randomness`, `Randomness` | `randomness` | Direct category. |
| H | `Random` | `randomness` | Synonym; present in the workbook but currently fails H's eligibility filter. |
| K | `Floating Point Operations` | `floating point` | Shortened category name. |
| C, K, H, F | `Unordered collections`, `unordered collections `, `Unordered Collections`, `unordered collections` | `unordered collection` | Case, whitespace and singular/plural normalization; H's rows with this label currently fail its eligibility filter. |
| C | `unordred collections ` | `unordered collection` | Source spelling error and trailing space. |
| C, K | `test case timeout`, `test case timeout `, `Test Case Timeout` | `other` | Timeout alone does not identify the underlying cause. |
| C, K | `too restrictive range`, `Too Restrictive Range` | `other` | An assertion constraint without a specified source of variation. |
| C, K | `platform dependency`, `Platform Dependency` | `other` | No platform category in the loop. |
| IDoFT | `NOD` | `unknown` | Non-deterministic test, with no cause specified by this category. Binary evaluation only. |
| F | `non-flaky` | `none` | Source's rerun-based negative label. |
| Authors, `flaky_tables.xlsx` | `Зависи от реда (и при разбъркване по модули)` | `test order dependency` | “Depends on order (also under per-module shuffle)”; conclusion in repository sheets, column L. |
| Authors, `flaky_tables.xlsx` | `Само при глобално разбъркване: вероятно артефакт` | Excluded | “Only under global shuffle: probably an artefact.” Excluded from both classes (`data/scripts/select_candidates.py:90`). |
| Authors' selector | `never failed` | `none` | Generated source label for presumed rerun negatives (`data/scripts/select_candidates.py:118`); verification limitation below. |
| K, H | `Hard to Classify`, `Hard to classify` | Excluded | No mapping; these rows already fail current source eligibility. Unmapped eligible Java labels would be silently skipped (`data/scripts/select_candidates.py:211`). |
| IDoFT | `ID`, `UD`, empty cell | Excluded | Present in the source CSV, outside the selected categories; no mapping is defined (`data/scripts/select_candidates.py:37`). |

IDoFT supplies `Category` from `idoft-py-data.csv`. Selection uses exact category strings and excludes `RepoDeleted` and `Rejected` statuses (`data/scripts/select_candidates.py:140`). Its definitions distinguish order-dependent victims and brittle tests, NIO, and NOD [`lam2020idoft`]. NIO means a test passes on its initial execution and fails when repeated. We map this execution-history dependence to `test order dependency`; this is a taxonomy decision, since repetition dependence alone does not establish dependence on a different test's position.

The mappings to `other` preserve the limited information in the source category. A timeout can arise from waiting, concurrency, network behaviour or another mechanism; a restrictive range can involve timing or numeric variation. Neither label warrants a more specific cause without inspecting its fix. Platform dependence also lacks a dedicated answer category (`data/scripts/common.py:46`).

For pymq, the authors attribute descriptor exhaustion to unreleased file descriptors and the operating system's open-file limit (`data/flaky_tables.xlsx`, `Обобщение!O6`; retained examples in `pymq!L4:O5`). We retain `test order dependency` because the authors' reruns establish order dependence, including under per-module shuffle. The resource leak is a mechanism behind that observed dependence. Rows marked as probable artefacts remain excluded. The webssh summary also warns about class setup being disrupted by global shuffle, but its detailed rows retain order-dependent conclusions after per-module shuffle (`Обобщение!O7`, `webssh!L2`).

FlakyCat's collected tests were found through flakiness keywords and cause-specific keywords in commit messages, then labelled using developers' explanations and fixes [`akli2023flakycat`]. We therefore treat a preference for causes that are easy to name in commit messages as a possible selection bias. The selector inherits these labels and extracts code from the fix commit's parent (`data/scripts/select_candidates.py:232`). FlakeBench's flaky labels likewise come from FlakyCat [`rahman2025flakylens`].

For the authors' source, non-flaky means no observed failure in 200 runs including default order and global shuffle (`data/scripts/select_candidates.py:133`; `data/flaky_tables.xlsx`, `Обобщение!F2:F7`, `M2:M7`). The selector infers this from test functions absent from the failure sheets and skips functions with a `skip` or `xfail` decorator, which never ran (`data/scripts/select_candidates.py`, `skipped`). Tests disabled in other ways (a `pytest.skip()` call in the body, collection filters in configuration) would still pass the filter. Matching by function name can only exclude extra tests, never admit a flaky one. 

FlakeBench negatives exclude known flaky tests and their test classes, then pass 100 reruns [`rahman2025flakylens`]. The rerun count applies to negatives only; the evidence text of the flaky top-ups says just that the cause label comes from FlakyCat. IDoFT and the selected FlakyCat sheets supply no non-flaky examples. Rerun negatives establish stability under the observed conditions only.

Ambiguous labels for the authors to review:

- Confirm that execution-history dependence is the intended scope of `test order dependency` for NIO.
- Retain the pymq order-dependent label while recording descriptor exhaustion as its mechanism; check the webssh summary warning against the per-module evidence.
- Review fixes for timeout, restrictive-range and platform labels if finer causes are needed; otherwise retain `other`.
- Decide whether excluded `Hard to Classify` / `Hard to classify` rows should eventually enter binary evaluation as `unknown`, subject to the same extraction requirements.
