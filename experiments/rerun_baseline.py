"""
Reruns the test suites that hold the dataset's IDoFT tests ten times in
shuffled order and records whether each dataset test passed or failed.
A test that both passes and fails across the ten runs counts as caught
by reruns.

Each repository is installed once in a Docker container, which is saved
as an image; every run then starts a fresh container from that image
without network access, so runs share no state.

Author: H. Hristov
"""

import argparse
import csv
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "data" / "scripts"))
from common import fetch_commit  # noqa: E402

DATA_FILE = Path(__file__).parent.parent / "data" / "dataset" / "flaky_dataset.jsonl"
OUTPUT_FOLDER = Path(__file__).parent.parent / "data" / "reruns"
RUNS = 10
INSTALL_SECONDS = 20 * 60
RUN_SECONDS = 30 * 60
# A test that hangs (often one that waits for the network) fails after this
# instead of stopping the whole suite.
TEST_SECONDS = 120
LIMITS = ["--cpus", "2", "--memory", "2g", "--pids-limit", "512"]
XML_MARKER = "=====JUNIT XML====="
CSV_LOCK = threading.Lock()

# Python by commit year: roughly the newest release a project could use then.
PYTHON_BY_YEAR = {2019: "3.7", 2020: "3.8", 2021: "3.9", 2022: "3.10", 2023: "3.11"}

# One attempt, the same for every repository: requirement files, the package
# with its usual test extras, then pytest with the shuffling plugin. Steps may
# fail; whether the target tests can be collected decides if the repository runs.
INSTALL = r"""
cp -r /src /work && cd /work
pip install -q "pip<24.1" "setuptools<70" wheel
for f in requirements.txt requirements-dev.txt requirements_dev.txt dev-requirements.txt \
         requirements-test.txt requirements_test.txt test-requirements.txt test_requirements.txt; do
  [ -f "$f" ] && pip install -r "$f"
done
if [ -f setup.py ] || [ -f pyproject.toml ]; then
  pip install -e ".[test,tests,testing,dev]" || pip install -e .
fi
pip install pytest pytest-random-order pytest-timeout
"""


def docker(*arguments, timeout=None):
    return subprocess.run(["docker", *arguments], capture_output=True, text=True, timeout=timeout)


def python_version(folder):
    year = int(subprocess.run(["git", "-C", str(folder), "log", "-1", "--format=%cs"],
                              capture_output=True, text=True, check=True).stdout[:4])
    return PYTHON_BY_YEAR.get(year, "3.6" if year < 2019 else "3.12")


def install(slug, folder, python, test_files, log):
    """Installs the repository and returns the saved image, or None with the reason."""
    container = f"rerun-install-{slug}"
    docker("rm", "-f", container)
    started = docker("run", "--detach", "--name", container, *LIMITS, "-v", f"{folder.resolve()}:/src:ro",
                     f"python:{python}", "sleep", "infinity")
    if started.returncode:
        return None, f"container did not start: {started.stderr.strip()}"
    try:
        try:
            result = docker("exec", container, "bash", "-c", INSTALL, timeout=INSTALL_SECONDS)
            log.write(result.stdout + result.stderr)
        except subprocess.TimeoutExpired:
            return None, "install timed out"
        collect = docker("exec", "-w", "/work", container, "python", "-m", "pytest", "--collect-only", "-q",
                         "-p", "no:cacheprovider", *test_files, timeout=600)
        log.write("\n$ pytest --collect-only\n" + collect.stdout + collect.stderr)
        if collect.returncode:
            return None, "target test files could not be collected"
        image = f"rerun-{slug}".lower()
        docker("commit", container, image)
        return image, ""
    finally:
        docker("rm", "-f", container)


def run_suite(image, seed):
    command = (f"cd /work && timeout {RUN_SECONDS} python -m pytest -p no:cacheprovider "
               f"--random-order-bucket=global --random-order-seed={seed} --timeout={TEST_SECONDS} "
               f"--junitxml=/tmp/report.xml; "
               f"echo exit=$?; echo {XML_MARKER}; cat /tmp/report.xml")
    started = time.time()
    result = docker("run", "--rm", "--network", "none", *LIMITS, image, "bash", "-c", command,
                    timeout=RUN_SECONDS + 300)
    return result.stdout + result.stderr, time.time() - started


def xml_document(text):
    """The JUnit XML alone: stderr from the container can follow its closing tag."""
    start = text.find("<")
    end_tag = "</testsuites>" if "</testsuites>" in text else "</testsuite>"
    return text[start:text.rfind(end_tag) + len(end_tag)]


def outcome(report, test_file, test_name):
    """passed, failed, skipped or missing for one dataset test in a JUnit report.
    Parametrised cases count together: any failure makes the test fail."""
    try:
        cases = list(ElementTree.fromstring(xml_document(report)).iter("testcase"))
    except ElementTree.ParseError:
        return "missing"
    module = Path(test_file).stem
    test_class, _, function = test_name.rpartition("::")
    found = []
    for case in cases:
        names = case.get("classname", "").split(".")
        if module not in names or (test_class and names[-1] != test_class):
            continue
        if case.get("name") == function or case.get("name", "").startswith(function + "["):
            found.append(case)
    if not found:
        return "missing"
    if any(case.find("failure") is not None or case.find("error") is not None for case in found):
        return "failed"
    if all(case.find("skipped") is not None for case in found):
        return "skipped"
    return "passed"


def rerun_repository(tests, writer, repositories):
    first = tests.iloc[0]
    folder = fetch_commit(first.repo_url, first.commit_sha)
    slug = folder.name.replace("@", "-")
    raw = OUTPUT_FOLDER / "raw" / slug
    raw.mkdir(parents=True, exist_ok=True)
    python = python_version(folder)

    started = time.time()
    with open(raw / "install.log", "w") as log:
        image, reason = install(slug, folder, python, sorted(set(tests.test_file)), log)
    with CSV_LOCK:
        repositories.writerow([first.cluster, first.commit_sha, python, "installed" if image else "not runnable",
                               reason, round(time.time() - started)])
    if not image:
        return

    try:
        for run in range(1, RUNS + 1):
            when = datetime.now(timezone.utc).isoformat(timespec="seconds")
            output, seconds = run_suite(image, seed=run)
            (raw / f"run_{run:02}.log").write_text(output)
            log_part, _, report = output.partition(XML_MARKER)
            exit_code = log_part.rsplit("exit=", 1)[-1].split()[0] if "exit=" in log_part else ""
            status = "timeout" if exit_code == "124" else "ok"
            rows = [[test.id, first.cluster, first.commit_sha, python, run, run,
                     outcome(report, test.test_file, test.test_name) if status == "ok" else "missing",
                     status, exit_code, round(seconds), when] for test in tests.itertuples()]
            with CSV_LOCK:
                writer.writerows(rows)
    finally:
        docker("rmi", "-f", image)


def reparse(runs_file, tests):
    """Reads every outcome again from the saved run logs, without running anything."""
    runs = pd.read_csv(runs_file, dtype=str)
    tests = tests.set_index("id")
    for row in runs.itertuples():
        if row.status != "ok":
            continue
        test = tests.loc[row.id]
        owner_and_name = test.repo_url.rstrip("/").removesuffix(".git").split("github.com/")[1]
        slug = f"{owner_and_name.replace('/', '__')}-{test.commit_sha[:12]}"
        log = (OUTPUT_FOLDER / "raw" / slug / f"run_{int(row.run):02}.log").read_text()
        runs.at[row.Index, "outcome"] = outcome(log.partition(XML_MARKER)[2], test.test_file, test.test_name)
    runs.to_csv(runs_file, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", type=int, help="only the first N repositories, for a trial")
    parser.add_argument("--workers", type=int, default=4, help="repositories handled at once")
    parser.add_argument("--reparse", action="store_true", help="only read the outcomes again from the saved logs")
    args = parser.parse_args()

    tests = pd.read_json(DATA_FILE, lines=True, dtype=False)
    tests = tests[tests.source_dataset == "IDoFT"]
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    runs_file, repositories_file = OUTPUT_FOLDER / "runs.csv", OUTPUT_FOLDER / "repositories.csv"
    if args.reparse:
        return reparse(runs_file, tests)
    done = set(pd.read_csv(repositories_file).commit) if repositories_file.exists() else set()
    groups = [group for (_, commit), group in tests.groupby(["cluster", "commit_sha"]) if commit not in done]
    groups = groups[:args.repositories] if args.repositories else groups

    with open(runs_file, "a", newline="", buffering=1) as runs, \
            open(repositories_file, "a", newline="", buffering=1) as repositories:
        writer, repository_writer = csv.writer(runs), csv.writer(repositories)
        if runs.tell() == 0:
            writer.writerow(["id", "repository", "commit", "python", "run", "seed", "outcome", "status",
                             "exit_code", "seconds", "started_utc"])
        if repositories.tell() == 0:
            repository_writer.writerow(["repository", "commit", "python", "install", "reason", "install_seconds"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for finished in [pool.submit(rerun_repository, group, writer, repository_writer) for group in groups]:
                finished.result()


if __name__ == "__main__":
    main()
