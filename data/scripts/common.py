"""
Shared pieces of the dataset scripts: the record format, the cause
vocabulary of the agentic loop, the leak guard and fetching one commit
of a repository.

Author: H. Hristov
"""

import re
import subprocess
from pathlib import Path

DATA_FOLDER = Path(__file__).parent.parent
REPOS_FOLDER = DATA_FOLDER / "raw" / "repos"
SOURCES_FOLDER = DATA_FOLDER / "raw" / "sources"
DATASET_FOLDER = DATA_FOLDER / "dataset"

# The CAUSE answers allowed by experiments/agentic_loop.py, plus "unknown"
# for flaky tests whose source gives no cause.
CAUSES = [
    "async wait", "concurrency", "test order dependency", "resource leak", "network", "time", "io",
    "randomness", "floating point", "unordered collection", "other", "none", "unknown",
]

SOURCE_TO_CAUSE = {
    "async wait": "async wait",
    "concurrency": "concurrency",
    "conccurency": "concurrency",
    "test order dependency": "test order dependency",
    "od": "test order dependency",
    "od-vic": "test order dependency",
    "od-brit": "test order dependency",
    "nio": "test order dependency",
    "resource leak": "resource leak",
    "ressource leak": "resource leak",
    "network": "network",
    "time": "time",
    "i_o": "io",
    "i/o": "io",
    "io": "io",
    "randomness": "randomness",
    "random": "randomness",
    "floating point operations": "floating point",
    "unordered collections": "unordered collection",
    "unordred collections": "unordered collection",
    "test case timeout": "other",
    "too restrictive range": "other",
    "platform dependency": "other",
    "nod": "unknown",
    "non-flaky": "none",
}

FIELDS = [
    "id", "language", "source_dataset", "repo_url", "commit_sha", "test_file", "test_name",
    "test_code", "code", "related_tests", "is_flaky", "category", "source_category",
    "label_evidence", "label_origin", "cut_method", "truncated", "leak_markers",
    "n_lines_test", "n_lines_code", "cluster", "license",
]

MAX_CODE_LINES = 300

# Words in comments or decorators that would tell a model the answer.
LEAK_WORDS = re.compile(r"flak|intermittent|non-?determinis|sporadic|unstable test|randomly fail", re.IGNORECASE)
RETRY_MARKERS = re.compile(
    r"^\s*@(?:pytest\.mark\.flaky|flaky|pytest\.mark\.rerun\w*|Flaky\w*|Retry\w*|RepeatedIfExceptionsTest|"
    r"RetryingTest|Rerun\w*)\b.*$",
    re.MULTILINE,
)


def cause_of(source_category):
    """Maps a label from any source to the loop's cause vocabulary."""
    key = str(source_category).strip().lower()
    if key not in SOURCE_TO_CAUSE:
        raise KeyError(f"no mapping for source category {source_category!r}")
    return SOURCE_TO_CAUSE[key]


def strip_leaks(code, comment_prefix):
    """Removes retry decorators and comment lines that mention flakiness.

    Returns the cleaned code and the list of lines that were removed, so
    the record can say what was taken out.
    """
    removed = [match.group(0).strip() for match in RETRY_MARKERS.finditer(code)]
    code = RETRY_MARKERS.sub("", code)

    kept = []
    for line in code.splitlines():
        comment = line.split(comment_prefix, 1)[1] if comment_prefix in line else ""
        if comment and LEAK_WORDS.search(comment):
            removed.append(line.strip())
            code_part = line.split(comment_prefix, 1)[0]
            if code_part.strip():
                kept.append(code_part.rstrip())
            continue
        kept.append(line)
    return "\n".join(kept), removed


def cap_lines(code, limit=MAX_CODE_LINES):
    lines = code.splitlines()
    if len(lines) <= limit:
        return code, False
    return "\n".join(lines[:limit]) + "\n# ... truncated", True


def git(folder, *arguments):
    return subprocess.run(
        ["git", "-C", str(folder), *arguments], capture_output=True, text=True, check=True, timeout=1800
    ).stdout


def full_sha(repo_url, sha):
    """GitHub serves single commits only by their full hash."""
    if len(sha) == 40:
        return sha
    owner_and_name = repo_url.rstrip("/").removesuffix(".git").split("github.com/")[1]
    return subprocess.run(
        ["gh", "api", f"repos/{owner_and_name}/commits/{sha}", "--jq", ".sha"],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout.strip()


def fetch_commit(repo_url, sha, checkout=True):
    """Fetches one commit of a repository without its history.

    With checkout=False only the trees arrive, and file contents are
    downloaded when read through `read_file`, which keeps large Java
    projects cheap.
    """
    owner_and_name = repo_url.rstrip("/").removesuffix(".git").split("github.com/")[1]
    folder = REPOS_FOLDER / f"{owner_and_name.replace('/', '__')}@{sha[:12]}"
    if (folder / ".git").exists() and subprocess.run(["git", "-C", str(folder), "rev-parse", "-q", "--verify", "HEAD"],
                                                    capture_output=True).returncode == 0:
        return folder

    folder.mkdir(parents=True, exist_ok=True)
    git(folder, "init", "--quiet")
    git(folder, "remote", "add", "origin", f"https://github.com/{owner_and_name}.git")
    git(folder, "fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", sha)
    if checkout:
        git(folder, "-c", "advice.detachedHead=false", "checkout", "--quiet", "FETCH_HEAD")
    else:
        git(folder, "update-ref", "HEAD", "FETCH_HEAD")
    return folder


def list_files(folder):
    return git(folder, "ls-tree", "-r", "--name-only", "HEAD").splitlines()


def prefetch(folder, suffix):
    """Downloads every file ending in `suffix` in one request. Without it a
    blob-less clone fetches files one round trip at a time as they are read,
    which takes hours on large Java projects."""
    missing = {line[1:] for line in git(folder, "rev-list", "--objects", "--missing=print", "HEAD").splitlines()
               if line.startswith("?")}
    wanted = [line.split()[2] for line in git(folder, "ls-tree", "-r", "HEAD").splitlines()
              if line.endswith(suffix) and line.split()[2] in missing]
    if wanted:
        subprocess.run(["git", "-C", str(folder), "-c", "fetch.negotiationAlgorithm=noop", "fetch", "--quiet",
                        "origin", "--no-tags", "--no-write-fetch-head", "--filter=blob:none", "--stdin"],
                       input="\n".join(wanted), capture_output=True, text=True, check=True, timeout=1800)


def read_file(folder, path):
    return git(folder, "show", f"HEAD:{path}")
