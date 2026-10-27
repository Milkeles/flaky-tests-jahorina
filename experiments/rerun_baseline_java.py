"""
The Java counterpart of rerun_baseline.py for the dataset's FlakyCat tests:
builds each Maven module that holds a dataset test once, then runs its test
suite ten times with Surefire's random class order and records whether each
dataset test passed or failed.

Surefire shuffles test classes, not the methods inside a class, so this is
weaker shuffling than the Python runs. Gradle builds have no built-in random
order and are recorded as not runnable.

With --local it runs without Docker, for machines that are already a sandbox
(a Kaggle session): every run starts from a fresh copy of the built project,
with the network cut by `unshare -n` where the machine allows it.

Author: H. Hristov
"""

import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))  # python -I leaves the script folder out
from rerun_baseline import CSV_LOCK, DATA_FILE, OUTPUT_FOLDER, RUN_SECONDS, RUNS, docker, fetch_commit, xml_document  # noqa: E402

JAVA_FOLDER = OUTPUT_FOLDER / "java"
# Maven downloads go to a per-repository folder on the data disk, mounted into the containers,
# so they do not fill the disk Docker keeps its images on. Deleted after the repository is done.
MAVEN_CACHE_FOLDER = DATA_FILE.parent.parent / "raw" / "maven-cache"
INSTALL_SECONDS = 30 * 60
LIMITS = ["--cpus", "2", "--memory", "4g", "--pids-limit", "1024"]
REPORT_MARKER = "=====SUREFIRE REPORT====="
# Stop starting new repositories when Docker's disk gets this full; Maven caches are large.
try:
    DOCKER_FOLDER = docker("info", "--format", "{{.DockerRootDir}}").stdout.strip() or "/"
except FileNotFoundError:  # no Docker: --local on a sandboxed machine
    DOCKER_FOLDER = "/"
MINIMUM_FREE_BYTES = 10 * 1024**3
# Plugins that check style, licences or signatures, not behaviour; skipping them only helps old builds finish.
LOCAL = False  # set by --local
LOCAL_WORK_FOLDER = Path("/tmp/reruns")
# Projects with more Maven modules than this take long to build and need a lot of disk.
LARGE_PROJECT_POMS = 30
SKIPS = ("-DskipTests -Dmaven.javadoc.skip=true -Dcheckstyle.skip -Drat.skip -Denforcer.skip -Dspotbugs.skip "
         "-Dfindbugs.skip -Dlicense.skip -Dgpg.skip -Djacoco.skip -Danimal.sniffer.skip")


def java_version(folder, module):
    """The release the pom asks for, else one fitting the commit year."""
    for pom in [PurePosixPath(module) / "pom.xml", PurePosixPath("pom.xml")]:
        text = read_file(folder, str(pom))
        found = re.search(r"<(?:maven\.compiler\.(?:source|release|target)|java\.version|release|source)>"
                          r"\s*(?:1\.)?(\d+)", text)
        if found:
            version = int(found.group(1))
            return "8" if version <= 8 else "11" if version <= 11 else "17"
    year = int(subprocess.run(["git", "-C", str(folder), "log", "-1", "--format=%cs"],
                              capture_output=True, text=True, check=True).stdout[:4])
    return "8" if year < 2019 else "11" if year < 2022 else "17"


def read_file(folder, path):
    return subprocess.run(["git", "-C", str(folder), "show", f"HEAD:{path}"], capture_output=True, text=True).stdout


def maven_module(files, test_file):
    """The nearest folder above the test file that has its own pom.xml."""
    folder = PurePosixPath(test_file).parent
    while str(folder) != ".":
        if f"{folder}/pom.xml" in files:
            return str(folder)
        folder = folder.parent
    return "."


def build_script(root, maven, module, test_classes):
    # The last step runs the dataset's test classes once, while the network is still on,
    # so that Maven downloads the test providers the offline runs need. It is not one of the ten runs.
    return (f"cd {root} && {maven} -B -q install -pl {module} -am {SKIPS} && "
            f"{maven} -B {goals(test_classes)} -pl {module} -Dtest={','.join(test_classes)} "
            f"-Dit.test={','.join(test_classes)} -DfailIfNoTests=false -Dsurefire.failIfNoSpecifiedTests=false "
            f"-Dmaven.test.failure.ignore=true {SKIPS.replace('-DskipTests ', '')}")


def run_script(root, maven, modules, test_classes, seed):
    reports = " ".join(f"{module}/target/{kind}-reports/TEST-*.xml"
                       for module in modules for kind in ("surefire", "failsafe"))
    return (f"cd {root} && timeout {RUN_SECONDS} {maven} -o -B {goals(test_classes)} -pl {','.join(modules)} "
            f"-Dsurefire.runOrder=random -Dsurefire.runOrder.random.seed={seed} "
            f"-Dfailsafe.runOrder=random -Dfailsafe.runOrder.random.seed={seed} "
            f"-Dmaven.test.failure.ignore=true -DfailIfNoTests=false -DtrimStackTrace=true; "
            f"echo exit=$?; for f in {reports}; do [ -f \"$f\" ] || continue; "
            f"echo {REPORT_MARKER}; cat \"$f\"; done")


def java_environment(java):
    home = f"/usr/lib/jvm/java-{java}-openjdk-amd64"
    return {**os.environ, "JAVA_HOME": home, "PATH": f"{home}/bin:{os.environ['PATH']}"}


def network_cut():
    """unshare -n where the machine allows it; Kaggle sessions may not."""
    allowed = shutil.which("unshare") and subprocess.run(["unshare", "-n", "true"], capture_output=True).returncode == 0
    return "unshare -n " if allowed else ""


def install_local(slug, folder, java, module, test_classes, cache, log):
    snapshot = LOCAL_WORK_FOLDER / slug / "snapshot"
    shutil.rmtree(snapshot.parent, ignore_errors=True)
    shutil.copytree(folder, snapshot, symlinks=True)
    script = build_script(snapshot, f"mvn -Dmaven.repo.local={cache}", module, test_classes)
    try:
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=INSTALL_SECONDS,
                                env=java_environment(java))
        log.write(result.stdout + result.stderr)
    except subprocess.TimeoutExpired:
        return None, "build timed out"
    if result.returncode:
        return None, "build failed"
    for test_class in test_classes:
        if not any(snapshot.glob(f"**/target/test-classes/**/{test_class}.class")):
            return None, f"test class {test_class} was not compiled"
    return snapshot, ""


def run_suite_local(snapshot, modules, test_classes, cache, java, seed):
    run_folder = snapshot.parent / "run"
    shutil.rmtree(run_folder, ignore_errors=True)
    shutil.copytree(snapshot, run_folder, symlinks=True)
    script = run_script(run_folder, f"mvn -Dmaven.repo.local={cache}", modules, test_classes, seed)
    started = time.time()
    try:
        result = subprocess.run([*network_cut().split(), "bash", "-c", script], capture_output=True, text=True,
                                timeout=RUN_SECONDS + 300, env=java_environment(java))
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired as timeout:
        output = f"exit=124\n{timeout}"
    return output, time.time() - started


def install(slug, folder, java, module, test_classes, cache, log):
    if LOCAL:
        return install_local(slug, folder, java, module, test_classes, cache, log)
    container = f"rerun-install-{slug}"
    docker("rm", "-f", container)
    started = docker("run", "--detach", "--name", container, *LIMITS, "-v", f"{folder.resolve()}:/src:ro",
                     "-v", f"{cache}:/root/.m2",
                     f"maven:3.9-eclipse-temurin-{java}", "sleep", "infinity")
    if started.returncode:
        return None, f"container did not start: {started.stderr.strip()}"
    script = "cp -r /src /work && " + build_script("/work", "mvn", module, test_classes)
    try:
        try:
            result = docker("exec", container, "bash", "-c", script, timeout=INSTALL_SECONDS)
            log.write(result.stdout + result.stderr)
        except subprocess.TimeoutExpired:
            return None, "build timed out"
        if result.returncode:
            return None, "build failed"
        for test_class in test_classes:
            check = docker("exec", container, "bash", "-c",
                           f"find /work -path '*target/test-classes/*' -name '{test_class}.class' | grep -q .")
            if check.returncode:
                return None, f"test class {test_class} was not compiled"
        image = f"rerun-{slug}".lower()
        docker("commit", container, image)
        return image, ""
    finally:
        docker("rm", "-f", container)


def remove_cache(cache, java):
    """The cache files belong to the container's root user, so a container deletes them."""
    if LOCAL:
        shutil.rmtree(cache, ignore_errors=True)
        return
    docker("run", "--rm", "-v", f"{cache}:/cache", f"maven:3.9-eclipse-temurin-{java}",
           "find", "/cache", "-mindepth", "1", "-delete")
    cache.rmdir()


def goals(test_classes):
    """Classes named *IT are integration tests, which Maven runs with Failsafe instead of Surefire."""
    return "surefire:test" + (" failsafe:integration-test" if any(c.endswith("IT") for c in test_classes) else "")


def run_suite(image, modules, test_classes, cache, java, seed):
    if LOCAL:
        return run_suite_local(image, modules, test_classes, cache, java, seed)
    command = run_script("/work", "mvn", modules, test_classes, seed)
    started = time.time()
    result = docker("run", "--rm", "--network", "none", *LIMITS, "-v", f"{cache}:/root/.m2:ro", image,
                    "bash", "-c", command,
                    timeout=RUN_SECONDS + 300)
    return result.stdout + result.stderr, time.time() - started


def outcome(reports, test_name):
    """passed, failed, skipped or missing for one dataset test (Class.method) in Surefire's reports."""
    test_class, _, method = test_name.rpartition(".")
    test_class = test_class.split(".")[-1]  # some names carry the package
    found = []
    for report in reports:
        try:
            cases = ElementTree.fromstring(xml_document(report)).iter("testcase")
        except ElementTree.ParseError:
            continue
        for case in cases:
            name = case.get("name", "")
            if case.get("classname", "").split(".")[-1].split("$")[0] == test_class and \
                    re.fullmatch(re.escape(method) + r"(\(.*\)|\[.*\])?", name):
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
    # Java commits were fetched without their files; this downloads them.
    subprocess.run(["git", "-C", str(folder), "checkout", "--quiet", "-f", "HEAD", "--", "."], capture_output=True)
    files = set(subprocess.run(["git", "-C", str(folder), "ls-tree", "-r", "--name-only", "HEAD"],
                               capture_output=True, text=True).stdout.split())
    slug = folder.name.replace("@", "-")
    raw = JAVA_FOLDER / "raw" / slug
    raw.mkdir(parents=True, exist_ok=True)
    modules = {maven_module(files, test.test_file) for test in tests.itertuples()}
    module = ",".join(sorted(modules))
    java = java_version(folder, sorted(modules)[0]) if "pom.xml" in files else ""

    def record(status, reason, seconds=0):
        with CSV_LOCK:
            repositories.writerow([first.cluster, first.commit_sha, java, module, status, reason, round(seconds)])

    if "pom.xml" not in files:
        return record("not runnable", "Gradle build" if any(f.startswith("build.gradle") for f in files)
                      else "no Maven or Gradle build")
    if min(shutil.disk_usage(DOCKER_FOLDER).free, shutil.disk_usage(OUTPUT_FOLDER).free) < MINIMUM_FREE_BYTES:
        return record("not attempted", "less than 10 GB of disk left")

    cache = MAVEN_CACHE_FOLDER / slug
    cache.mkdir(parents=True, exist_ok=True)
    started = time.time()
    test_classes = sorted({test.test_name.rpartition(".")[0].split(".")[-1] for test in tests.itertuples()})
    with open(raw / "install.log", "w") as log:
        image, reason = install(slug, folder, java, module, test_classes, cache, log)
    record("installed" if image else "not runnable", reason, time.time() - started)
    if not image:
        return remove_cache(cache, java)

    try:
        for run in range(1, RUNS + 1):
            when = datetime.now(timezone.utc).isoformat(timespec="seconds")
            output, seconds = run_suite(image, sorted(modules), test_classes, cache, java, seed=run)
            (raw / f"run_{run:02}.log").write_text(output)
            log_part, *reports = output.split(REPORT_MARKER)
            exit_code = log_part.rsplit("exit=", 1)[-1].split()[0] if "exit=" in log_part else ""
            status = "timeout" if exit_code == "124" else "ok"
            rows = [[test.id, first.cluster, first.commit_sha, java, run, run,
                     outcome(reports, test.test_name) if status == "ok" else "missing",
                     status, exit_code, round(seconds), when] for test in tests.itertuples()]
            with CSV_LOCK:
                writer.writerows(rows)
    finally:
        if LOCAL:
            shutil.rmtree(image.parent, ignore_errors=True)
        else:
            docker("rmi", "-f", image)
        remove_cache(cache, java)


def pom_count(tests):
    folder = fetch_commit(tests.repo_url.iloc[0], tests.commit_sha.iloc[0], checkout=False)
    files = subprocess.run(["git", "-C", str(folder), "ls-tree", "-r", "--name-only", "HEAD"],
                           capture_output=True, text=True).stdout.split()
    return sum(path.endswith("pom.xml") for path in files)


def pilot_order(cluster):
    """A fixed, random-looking order of repositories, so the pilot sample is not hand-picked."""
    return hashlib.sha256(f"20261207|{cluster}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repositories", type=int, help="only the first N repositories in the fixed order")
    parser.add_argument("--workers", type=int, default=2, help="repositories handled at once")
    parser.add_argument("--size", choices=["small", "large", "all"], default="all",
                        help=f"large: more than {LARGE_PROJECT_POMS} pom.xml files; lets big projects run elsewhere")
    parser.add_argument("--shard", default="0/1", help="k/n: only every n-th repository from the k-th (0-based)")
    parser.add_argument("--local", action="store_true", help="run without Docker on a machine that is a sandbox")
    parser.add_argument("--skip", type=Path, help="repositories.csv from another machine, whose projects are done")
    args = parser.parse_args()
    global LOCAL
    LOCAL = args.local

    tests = pd.read_json(DATA_FILE, lines=True, dtype=False)
    tests = tests[tests.source_dataset.str.startswith("FlakyCat")]
    JAVA_FOLDER.mkdir(parents=True, exist_ok=True)
    runs_file, repositories_file = JAVA_FOLDER / "runs.csv", JAVA_FOLDER / "repositories.csv"
    done = set()
    for done_file in [repositories_file, args.skip]:
        if done_file and done_file.exists():
            done |= set(pd.read_csv(done_file)[["repository", "commit"]].itertuples(index=False, name=None))
    groups = sorted(tests.groupby(["cluster", "commit_sha"]), key=lambda item: pilot_order(item[0][0]) + item[0][1])
    groups = [group for (_, commit), group in groups]
    groups = groups[:args.repositories] if args.repositories else groups
    groups = [group for group in groups if (group.cluster.iloc[0], group.commit_sha.iloc[0]) not in done]
    if args.size != "all":
        groups = [group for group in groups if (pom_count(group) > LARGE_PROJECT_POMS) == (args.size == "large")]
    shard, shards = map(int, args.shard.split("/"))
    groups = groups[shard::shards]

    with open(runs_file, "a", newline="", buffering=1) as runs, \
            open(repositories_file, "a", newline="", buffering=1) as repositories:
        writer, repository_writer = csv.writer(runs), csv.writer(repositories)
        if runs.tell() == 0:
            writer.writerow(["id", "repository", "commit", "java", "run", "seed", "outcome", "status",
                             "exit_code", "seconds", "started_utc"])
        if repositories.tell() == 0:
            repository_writer.writerow(["repository", "commit", "java", "module", "install", "reason",
                                        "install_seconds"])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for finished in [pool.submit(rerun_repository, group, writer, repository_writer) for group in groups]:
                finished.result()


if __name__ == "__main__":
    main()
