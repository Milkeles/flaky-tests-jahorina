"""
Picks the tests that go into the dataset and writes them as candidate
lists for the extractors, with their labels. More candidates are drawn
than needed, because some tests cannot be found or reach no project code;
build_dataset.py keeps the first ones that extract cleanly.

Sources:
  flaky_tables.xlsx    the authors' reruns of 6 Python repositories
  IDoFT py-data.csv    Python flaky tests (order-dependent, NIO, NOD)
  FlakyCat             Java flaky tests with manually assigned causes
  FlakeBench           Java non-flaky tests (100 reruns each)

Author: H. Hristov
"""

import argparse
import ast
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA_FOLDER, SOURCES_FOLDER, cause_of, fetch_commit, full_sha

SEED = 20261130
TABLES = DATA_FOLDER / "flaky_tables.xlsx"
CANDIDATES_FOLDER = DATA_FOLDER / "raw" / "candidates"

XLSX_FLAKY_PER_REPO = 12
XLSX_STABLE_PER_REPO = 22
IDOFT_PER_CATEGORY = {"NOD": 48, "OD-Vic": 32, "OD-Brit": 32, "NIO": 24}
JAVA_FLAKY_PER_CAUSE = {
    "async wait": 22, "concurrency": 22, "test order dependency": 22, "unordered collection": 22, "time": 22,
    "network": 22, "randomness": 15, "resource leak": 12, "floating point": 6, "io": 6, "other": 8,
}
JAVA_STABLE = 200
REPO_COLUMNS = {"Хранилище": "name", "URL": "url", "Commit": "sha"}


def repositories_from_tables():
    summary = pd.read_excel(TABLES, sheet_name=0).rename(columns=REPO_COLUMNS)
    summary["url"] = summary.url.str.replace(r"/tree/.*$", "", regex=True)
    return summary[["name", "url", "sha"]].to_dict("records")


def skipped(node):
    """A skipped test never ran, so passing 200 runs says nothing about it."""
    return any(re.search(r"skip|xfail", ast.unparse(decorator)) for decorator in node.decorator_list)


def python_tests_in(folder):
    """Every test function in the checkout, as (path, class or None, function, line)."""
    found = []
    for path in sorted(folder.rglob("*.py")):
        relative = path.relative_to(folder)
        if not (path.name.startswith("test") or path.name.endswith("_test.py")):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test") and not skipped(node):
                found.append((str(relative), None, node.name, node.lineno))
            if isinstance(node, ast.ClassDef):
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name.startswith("test") and not skipped(member):
                        found.append((str(relative), node.name, member.name, member.lineno))
    return found


def table_candidates(randomness):
    """Flaky and never-failing tests from the authors' own reruns."""
    candidates = []
    for repository in repositories_from_tables():
        sha = full_sha(repository["url"], repository["sha"])
        try:
            sheet = pd.read_excel(TABLES, sheet_name=repository["name"])
        except ValueError:
            sheet = pd.DataFrame()

        flaky_functions = set()
        rows = []
        for row in sheet.to_dict("records"):
            if not isinstance(row.get("Тест"), str):
                continue
            node = re.sub(r"\[.*\]$", "", row["Тест"])
            path, line = re.match(r"([^:]+):(\d+)", row["Дефиниран в"]).groups()
            flaky_functions.add(node.split("::")[-1])
            if "артефакт" in str(row["Заключение"]):
                continue
            rows.append((path, int(line), node, row))

        by_definition = {}
        for path, line, node, row in rows:
            by_definition.setdefault((path, line), (node, row))
        picked = list(by_definition.items())
        randomness.shuffle(picked)
        for (path, line), (node, row) in sorted(picked[:XLSX_FLAKY_PER_REPO]):
            *classes, function = node.split("::")
            candidates.append({
                "id": f"py-tables-{repository['name'].split()[0]}-{classes[-1] if classes else 'module'}-{function}",
                "language": "python", "source_dataset": "flaky_tables.xlsx",
                "repo_url": repository["url"], "commit_sha": sha,
                "test_file": path, "function": function, "class_name": classes[-1] if classes else None, "line": line,
                "is_flaky": True, "category": cause_of("od"), "source_category": row["Заключение"],
                "label_evidence": (
                    f"default order {row['Контрола (подредба по подразбиране)']} failed; global shuffle r100 "
                    f"{row['Глобално r100']}; per-module shuffle r100 {row['По модули r100']}; IDoFT {row['IDoFT']}; "
                    f"error: {row['Съобщение за грешка']}"
                ),
                "label_origin": "authors' reruns (200 runs: default order + global shuffle)",
                "related_tests": str(row.get(sheet.columns[15], "") or "").strip(),
            })

        folder = fetch_commit(repository["url"], sha)
        stable = [test for test in python_tests_in(folder) if test[2] not in flaky_functions]
        flaky_files = {path for path, _, _, _ in rows}
        near = [test for test in stable if test[0] in flaky_files]
        far = [test for test in stable if test[0] not in flaky_files]
        randomness.shuffle(near)
        randomness.shuffle(far)
        half = XLSX_STABLE_PER_REPO // 2
        chosen = near[:half] + far[:XLSX_STABLE_PER_REPO - min(half, len(near))]
        for path, class_name, function, line in chosen:
            candidates.append({
                "id": f"py-tables-{repository['name'].split()[0]}-stable-{class_name or 'module'}-{function}",
                "language": "python", "source_dataset": "flaky_tables.xlsx",
                "repo_url": repository["url"], "commit_sha": sha,
                "test_file": path, "function": function, "class_name": class_name, "line": line,
                "is_flaky": False, "category": "none", "source_category": "never failed",
                "label_evidence": "passed all 200 runs (default order and global shuffle)",
                "label_origin": "authors' reruns (200 runs: default order + global shuffle)",
                "related_tests": "",
            })
    return candidates


def idoft_candidates(randomness, excluded_repositories):
    rows = pd.read_csv(SOURCES_FOLDER / "idoft-py-data.csv", dtype=str).fillna("")
    rows = rows[~rows.Status.str.strip().isin(["RepoDeleted", "Rejected"])]
    rows = rows[~rows["Project URL"].str.rstrip("/").isin(excluded_repositories)]
    node_column = [column for column in rows.columns if column.startswith("Pytest Test Name")][0]

    candidates, per_repository = [], Counter()
    for category, wanted in IDOFT_PER_CATEGORY.items():
        pool = rows[rows.Category == category].sample(frac=1, random_state=randomness.randrange(2**31))
        taken, seen = 0, set()
        for row in pool.to_dict("records"):
            repository = row["Project URL"].rstrip("/")
            node = re.sub(r"\[.*\]$", "", row[node_column])
            if taken >= wanted or per_repository[repository] >= 2 or (repository, node) in seen:
                continue
            path, *classes, function = node.split("::")
            seen.add((repository, node))
            per_repository[repository] += 1
            taken += 1
            candidates.append({
                "id": f"py-idoft-{category.lower()}-{repository.split('/')[-1]}-{classes[-1] if classes else 'module'}-{function}",
                "language": "python", "source_dataset": "IDoFT",
                "repo_url": repository, "commit_sha": row["SHA Detected"],
                "test_file": path, "function": function, "class_name": classes[-1] if classes else None, "line": None,
                "is_flaky": True, "category": cause_of(category), "source_category": category,
                "label_evidence": f"IDoFT status {row['Status'] or 'n/a'}; PR {row['PR Link'] or 'n/a'}; {row['Notes']}".strip("; "),
                "label_origin": "IDoFT (iDFlakies/iPFlakies reruns)",
                "related_tests": "",
            })
    return candidates


def parent_of(repository, sha):
    owner_and_name = repository.split("github.com/")[1]
    return subprocess.run(
        ["gh", "api", f"repos/{owner_and_name}/commits/{sha}", "--jq", ".parents[0].sha"],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout.strip()


def flakycat_rows():
    """FlakyCat sheets that name a fix commit, a test file and a method, as one table."""
    workbook = SOURCES_FOLDER / "Dataset_informations.xlsx"
    collected = pd.read_excel(workbook, sheet_name="collected")
    costa = pd.read_excel(workbook, sheet_name="Costa et al,")
    habchi = pd.read_excel(workbook, sheet_name="Habchi et al,")

    rows = []
    for row in collected.dropna(subset=["sha", "file", "function name"]).to_dict("records"):
        rows.append(("FlakyCat (collected)", f"https://github.com/{str(row['project']).strip().removeprefix('https://github.com/')}", row["sha"], row["file"],
                     row["function name"], row["category"], row["Commit link"]))
    costa = costa[costa[" Language"].str.strip().str.lower() == "java"]
    for row in costa.dropna(subset=["SHA", "TestClass", "TestMethod"]).to_dict("records"):
        repository = re.match(r"(https://github\.com/[^/]+/[^/]+)", str(row["URL Issue"]))
        if repository:
            rows.append(("FlakyCat (Costa et al.)", repository.group(1), row["SHA"], row["TestClass"],
                         row["TestMethod"], row["Category"], row["commit link"]))
    for row in habchi.dropna(subset=["Commit"]).to_dict("records"):
        if str(row["comment"]).strip() != "ok":
            continue
        if "." not in str(row["Test Name"]):
            continue
        test_class, method = str(row["Test Name"]).rsplit(".", 1)
        rows.append(("FlakyCat (Habchi et al.)", f"https://github.com/{row['Name']}", row["Commit"], test_class,
                     method, row["Categories \nfinal decision"], row["GitHub URL"]))
    return rows


def java_flaky_candidates(randomness):
    pool = {}
    for source, repository, sha, test_file, method, category, fix_link in flakycat_rows():
        try:
            cause = cause_of(category)
        except KeyError:
            continue
        test_class = Path(str(test_file)).stem if str(test_file).endswith(".java") else test_file
        test_file = test_file if str(test_file).endswith(".java") else None
        pool.setdefault(cause, []).append({
            "source_dataset": source, "repo_url": repository.rstrip("/"), "fix_sha": str(sha).strip(),
            "test_file": str(test_file).strip() if test_file else None, "test_class": test_class,
            "test_method": str(method).strip(), "source_category": category, "fix_link": fix_link,
        })

    candidates, per_repository = [], Counter()
    for cause, wanted in JAVA_FLAKY_PER_CAUSE.items():
        options = pool.get(cause, [])
        randomness.shuffle(options)
        taken = 0
        for option in options:
            if taken >= wanted or per_repository[option["repo_url"]] >= 3:
                continue
            try:
                flaky_version = parent_of(option["repo_url"], option["fix_sha"])
            except subprocess.CalledProcessError:
                continue
            per_repository[option["repo_url"]] += 1
            taken += 1
            candidates.append({
                "id": f"java-flakycat-{option['repo_url'].split('/')[-1]}-{option['test_class'] or 'x'}-{option['test_method']}",
                "language": "java", "source_dataset": option["source_dataset"],
                "repo_url": option["repo_url"], "commit_shas": [flaky_version],
                "test_class": option["test_class"], "test_method": option["test_method"],
                "test_file": option["test_file"], "module": None, "known_test_code": None,
                "is_flaky": True, "category": cause, "source_category": option["source_category"],
                "label_evidence": f"fixed in {option['fix_link']}; code taken from its parent commit",
                "label_origin": "FlakyCat manual classification of the developers' fix",
                "related_tests": "",
            })
    return candidates


def java_top_up_candidates(randomness, already):
    """Order-dependent tests from iFixFlakies, then FlakeBench flaky tests for causes still short."""
    taken_methods = {candidate["test_method"] for candidate in already}
    have = Counter(candidate["category"] for candidate in already)
    per_repository = Counter(candidate["repo_url"] for candidate in already)
    candidates = []

    ifixflakies = pd.read_excel(SOURCES_FOLDER / "Dataset_informations.xlsx", sheet_name="IfixFlakies")
    ifixflakies = ifixflakies[ifixflakies.Comment.astype(str).str.strip() == "ok"]
    name_column = [column for column in ifixflakies.columns if column.startswith("Fully-Qualified")][0]
    for row in ifixflakies.sample(frac=1, random_state=randomness.randrange(2**31)).to_dict("records"):
        owner = IFIXFLAKIES_OWNERS.get(str(row["Project"]).strip())
        repository = f"https://github.com/{owner}"
        test_class, method = str(row[name_column]).rsplit(".", 1)
        if have["test order dependency"] >= JAVA_FLAKY_PER_CAUSE["test order dependency"]:
            break
        if not owner or per_repository[repository] >= 2 or method in taken_methods:
            continue
        have["test order dependency"] += 1
        per_repository[repository] += 1
        taken_methods.add(method)
        candidates.append(java_candidate(
            "FlakyCat (iFixFlakies)", repository, [row["SHA Detected"]], test_class, method, None,
            None if row["Module Path"] == "." else row["Module Path"], None, "test order dependency", row["Category"],
            f"iDFlakies detection, fix PR {row['PR Link']} ({row['Status']})", "iFixFlakies (iDFlakies reruns)",
        ))

    tests = pd.read_csv(SOURCES_FOLDER / "Flakicat_dataset_with_modules.csv", dtype=str)
    shas_of = flakebench_shas()
    flaky = tests[tests.label != "non-flaky"].sample(frac=1, random_state=randomness.randrange(2**31))
    for row in flaky.itertuples():
        cause = cause_of(row.label)
        name = row.project.split("_", 1)[-1].lower()
        if "." not in row.test_name:
            continue
        test_class, method = row.test_name.rsplit(".", 1)
        if have[cause] >= JAVA_FLAKY_PER_CAUSE[cause] or name not in shas_of or method in taken_methods:
            continue
        repository, commit_shas = shas_of[name]
        if per_repository[f"https://github.com/{repository}"] >= 3:
            continue
        have[cause] += 1
        per_repository[f"https://github.com/{repository}"] += 1
        taken_methods.add(method)
        candidates.append(java_candidate(
            "FlakeBench", f"https://github.com/{repository}", commit_shas, test_class, method, None,
            module_of(row), row.full_code, cause, row.label,
            "FlakeBench flaky test, cause label from FlakyCat", "FlakeBench labels",
        ))
    return candidates


IFIXFLAKIES_OWNERS = {
    "wildfly": "wildfly/wildfly", "http-request": "kevinsawicki/http-request", "dubbo": "apache/dubbo",
    "shardingsphere-elasticjob": "apache/shardingsphere-elasticjob", "struts": "apache/struts",
    "openpojo": "OpenPojo/openpojo", "aismessages": "tbsalling/aismessages", "wikidata-toolkit": "Wikidata/Wikidata-Toolkit",
    "marine-api": "ktuukkan/marine-api", "dropwizard": "dropwizard/dropwizard",
    "spring-data-envers": "spring-projects/spring-data-envers", "undertow": "undertow-io/undertow", "cukes": "ctco/cukes",
    "java-monitoring-client-library": "google/java-monitoring-client-library", "jfreechart": "jfree/jfreechart",
    "unix4j": "tools4j/unix4j",
}


def java_candidate(source, repository, commit_shas, test_class, method, test_file, module, known_code,
                   cause, source_category, evidence, origin):
    return {
        "id": f"java-{source.split()[0].lower()}-{repository.split('/')[-1]}-{test_class.split('.')[-1]}-{method}",
        "language": "java", "source_dataset": source,
        "repo_url": repository, "commit_shas": commit_shas,
        "test_class": test_class, "test_method": method, "test_file": test_file, "module": module,
        "known_test_code": known_code,
        "is_flaky": cause != "none", "category": cause, "source_category": source_category,
        "label_evidence": evidence, "label_origin": origin, "related_tests": "",
    }


def module_of(row):
    return None if pd.isna(row.module) or row.module in (".", "unknown") else row.module


def flakebench_shas():
    shas = pd.read_csv(SOURCES_FOLDER / "filtered_tests_with_owner_sha.csv", header=None, names=["repo", "shas"], dtype=str)
    return {row.repo.split("/")[1].lower(): (row.repo, row.shas.split(";")) for row in shas.itertuples()}


def java_stable_candidates(randomness):
    tests = pd.read_csv(SOURCES_FOLDER / "Flakicat_dataset_with_modules.csv", dtype=str)
    shas_of = flakebench_shas()

    stable = tests[tests.label == "non-flaky"].sample(frac=1, random_state=randomness.randrange(2**31))
    candidates, per_project = [], Counter()
    for row in stable.itertuples():
        name = row.project.split("_", 1)[-1].lower()
        if name not in shas_of or per_project[row.project] >= 3 or len(candidates) >= JAVA_STABLE or "." not in row.test_name:
            continue
        repository, commit_shas = shas_of[name]
        test_class, method = row.test_name.rsplit(".", 1)
        per_project[row.project] += 1
        candidates.append({
            "id": f"java-flakebench-{name}-{test_class}-{method}",
            "language": "java", "source_dataset": "FlakeBench",
            "repo_url": f"https://github.com/{repository}", "commit_shas": commit_shas,
            "test_class": test_class, "test_method": method, "test_file": None,
            "module": module_of(row),
            "known_test_code": row.full_code,
            "is_flaky": False, "category": "none", "source_category": "non-flaky",
            "label_evidence": "FlakeBench non-flaky: passed 100 reruns (Rahman et al., 2025)",
            "label_origin": "FlakeBench reruns",
            "related_tests": "",
        })
    return candidates


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    print(f"{path.name}: {len(records)} candidates")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["tables", "idoft", "java-flaky", "java-stable"], nargs="*")
    args = parser.parse_args()
    wanted = set(args.only or ["tables", "idoft", "java-flaky", "java-stable"])
    tables_repositories = {repository["url"].rstrip("/") for repository in repositories_from_tables()}
    if "tables" in wanted:
        write(CANDIDATES_FOLDER / "python_tables.jsonl", table_candidates(random.Random(SEED)))
    if "idoft" in wanted:
        write(CANDIDATES_FOLDER / "python_idoft.jsonl", idoft_candidates(random.Random(SEED + 1), tables_repositories))
    if "java-flaky" in wanted:
        flaky = java_flaky_candidates(random.Random(SEED + 2))
        write(CANDIDATES_FOLDER / "java_flaky.jsonl", flaky + java_top_up_candidates(random.Random(SEED + 4), flaky))
    if "java-stable" in wanted:
        write(CANDIDATES_FOLDER / "java_stable.jsonl", java_stable_candidates(random.Random(SEED + 3)))


if __name__ == "__main__":
    main()
