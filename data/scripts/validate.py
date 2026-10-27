"""
Checks the dataset before it goes to the agentic loop: every record has
all fields and a known cause, ids are unique, nothing is empty, there are
enough tests for the power analysis, and no code still tells the model
the answer. Prints the composition tables used in the datasheet.

Author: H. Hristov
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import CAUSES, DATASET_FOLDER, FIELDS, LEAK_WORDS

REQUIRED_TESTS = 442


def table(title, counts):
    print(f"\n{title}")
    for key, count in sorted(counts.items(), key=lambda item: (-item[1], str(item[0]))):
        print(f"  {count:4}  {key}")


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATASET_FOLDER / "flaky_dataset.jsonl"
    records = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    problems = []

    ids = Counter(record["id"] for record in records)
    problems += [f"duplicate id {name}" for name, count in ids.items() if count > 1]
    for record in records:
        missing = [field for field in FIELDS if field not in record]
        if missing:
            problems.append(f"{record['id']}: missing {missing}")
        if record["category"] not in CAUSES:
            problems.append(f"{record['id']}: unknown cause {record['category']!r}")
        if record["is_flaky"] == (record["category"] == "none"):
            problems.append(f"{record['id']}: is_flaky does not agree with cause {record['category']!r}")
        if not record["code"].strip() or not record["test_code"].strip():
            problems.append(f"{record['id']}: empty code")
        for part in ("test_code", "code"):
            for line in record[part].splitlines():
                if LEAK_WORDS.search(line):
                    problems.append(f"{record['id']}: {part} still mentions flakiness: {line.strip()[:90]}")

    flaky = sum(record["is_flaky"] for record in records)
    if len(records) < REQUIRED_TESTS:
        problems.append(f"only {len(records)} tests, the power analysis needs {REQUIRED_TESTS}")

    print(f"{len(records)} tests: {flaky} flaky, {len(records) - flaky} not flaky")
    table("Language and label", Counter((record["language"], record["is_flaky"]) for record in records))
    table("Cause", Counter((record["language"], record["category"]) for record in records))
    table("Source", Counter((record["source_dataset"], record["is_flaky"]) for record in records))
    clusters = Counter(record["cluster"] for record in records)
    print(f"\n{len(clusters)} repositories; most tests from one: {clusters.most_common(6)}")
    print(f"truncated: {sum(record['truncated'] for record in records)}, "
          f"leak lines removed: {sum(len(record['leak_markers']) for record in records)}")
    licences = Counter(record["license"] for record in records)
    table("Licence", licences)

    if problems:
        print(f"\n{len(problems)} problems:")
        print("\n".join(f"  {problem}" for problem in problems[:80]))
        sys.exit(1)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
