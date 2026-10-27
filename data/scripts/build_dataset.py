"""
Joins the candidate labels with what the extractors found and writes the
final dataset. A candidate is dropped when its test was not found, when
it reaches no project code, or when its test code repeats one already
kept. Non-flaky tests are then trimmed so that both classes are about
the same size.

Author: H. Hristov
"""

import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import DATASET_FOLDER, FIELDS

CANDIDATES_FOLDER = Path(__file__).parent.parent / "raw" / "candidates"
LICENCE_CACHE = Path(__file__).parent.parent / "raw" / "licences.json"
SEED = 20261130
SLICES = ["python_tables", "python_idoft", "java_flaky", "java_stable"]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()] if path.exists() else []


def joined(slice_name):
    labels = {candidate["id"]: candidate for candidate in read_jsonl(CANDIDATES_FOLDER / f"{slice_name}.jsonl")}
    extracted = read_jsonl(CANDIDATES_FOLDER / f"{slice_name}.extracted.jsonl")
    kept, dropped = [], Counter()
    for found in extracted:
        if found["id"] not in labels:
            continue
        if found.get("problem") or not found.get("code", "").strip() or not found.get("test_code", "").strip():
            dropped[(found.get("problem") or "empty code")[:60]] += 1
            continue
        if found.get("match_ratio") is not None and found["match_ratio"] < 0.9:
            dropped["test differs from the labelled version"] += 1
            continue
        kept.append({**labels[found["id"]], **found})
    return kept, dropped


def licence_of(repo_url, cache):
    if repo_url not in cache:
        owner_and_name = repo_url.split("github.com/")[1]
        result = subprocess.run(
            ["gh", "api", f"repos/{owner_and_name}", "--jq", '.license.spdx_id // "none"'],
            capture_output=True, text=True, timeout=60,
        )
        cache[repo_url] = result.stdout.strip() or "unknown"
    return cache[repo_url]


def as_record(test, licences):
    record = {field: test.get(field) for field in FIELDS}
    record["commit_sha"] = test.get("commit_sha") or (test.get("commit_shas") or [None])[0]
    record["cluster"] = test["repo_url"].split("github.com/")[1].lower()
    record["license"] = licence_of(test["repo_url"], licences)
    record["related_tests"] = test.get("related_tests") or ""
    record["leak_markers"] = test.get("leak_markers") or []
    return record


def main():
    licences = json.loads(LICENCE_CACHE.read_text()) if LICENCE_CACHE.exists() else {}
    pool, seen_code = [], set()
    for slice_name in SLICES:
        kept, dropped = joined(slice_name)
        print(f"{slice_name}: {len(kept)} usable, dropped {sum(dropped.values())} {dict(dropped)}")
        for test in kept:
            fingerprint = " ".join(test["test_code"].split())
            if fingerprint in seen_code:
                continue
            seen_code.add(fingerprint)
            pool.append(test)

    flaky = [test for test in pool if test["is_flaky"]]
    stable = [test for test in pool if not test["is_flaky"]]
    python_stable = [test for test in stable if test["language"] == "python"]
    java_stable = [test for test in stable if test["language"] == "java"]
    random.Random(SEED).shuffle(java_stable)
    stable = python_stable + java_stable[:max(0, len(flaky) - len(python_stable))]

    records = [as_record(test, licences) for test in flaky + stable]
    records.sort(key=lambda record: (record["language"] != "python", record["id"]))
    LICENCE_CACHE.write_text(json.dumps(licences, indent=1, sort_keys=True))

    DATASET_FOLDER.mkdir(parents=True, exist_ok=True)
    output = DATASET_FOLDER / "flaky_dataset.jsonl"
    output.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    print(f"{output}: {len(records)} tests, {len(flaky)} flaky, {len(stable)} not flaky")


if __name__ == "__main__":
    main()
