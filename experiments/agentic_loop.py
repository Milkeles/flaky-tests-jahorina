"""
Agentic loop that reads test code and context and passes
it with designed prompts to the LLMs, then saves the results,
ensuring experimental consistency and traceability.

Author: H. Hristov
"""

import argparse
import hashlib
import json
import subprocess
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd


SANDBOX_IMAGE = "flaky-tests-sandbox"
LOCAL_MODEL_SERVER = "http://localhost:11434/api/chat"
LOCAL_CONTEXT_TOKENS = 16384
SANDBOX_FOLDER = Path(__file__).parent / "sandbox"
DEFAULT_RESPONSE_FILE = Path(__file__).parent.parent / "data" / "outputs.csv"

# The code goes before the instructions: with long inputs, models answer
# better when the question comes last.
CODE_NOTE = (
    "Above are excerpts from an open-source project: a test with its setup and helpers, and the production "
    "code it reaches. Both were extracted by static analysis, so parts may be missing or cut short."
)

QUESTION = (
    "A test is flaky if, with the test and production code unchanged, it can pass in one run and fail in "
    "another under conditions that really occur on developers' machines and CI servers, such as a different "
    "thread schedule, timing, clock or environment, or state left behind by earlier test runs. A failure is "
    "a failed assertion, an uncaught error or a timeout. "
    "Is this test flaky? If it is, what is the main cause?"
)

# One line per cause, so that neighbouring causes (async wait and concurrency,
# randomness and unordered collection) mean the same to every model and to
# the labels in data/dataset/label_mapping.md.
ANSWER_FORMAT = """Using the clock, random values or the file system does not make a test flaky by itself: it must be able to change whether the test passes.

Causes:
- async wait: the test does not properly wait for an asynchronous call to finish, for example it sleeps for a fixed time
- concurrency: threads or processes interact in an unexpected way, such as a data race or a deadlock
- test order dependency: the result depends on state set or left behind by other tests or earlier runs of the same test, such as globals, class fields, files, databases or mocks
- resource leak: memory, file handles, connections or threads are not released
- network: the test depends on network availability, latency or a remote service
- time: the result depends on the system clock, its precision, the date or the time zone
- io: the test depends on the file system or other input and output
- randomness: random values can decide whether the test passes
- floating point: the result depends on floating-point precision or rounding
- unordered collection: the test assumes an order in a collection that does not guarantee one, such as a set, a hash map or JSON keys
- other: any other cause, such as a platform dependency, a timeout or a too narrow expected range

Answer with exactly two lines and nothing else:
FLAKY: yes or no
CAUSE: one cause name written exactly as in the list, or none if the test is not flaky"""

STRATEGIES = {
    "zero-shot": [
        f"{CODE_NOTE}\n\n{QUESTION}\n\n{ANSWER_FORMAT}",
    ],
    "sequence": [
        f"{CODE_NOTE}\n\nExplain what the test does and which parts of the production code it depends on.",
        "List what can differ between runs of this test on unchanged code, if anything: timing, threads, "
        "state left by earlier tests, ordering, randomness, the clock, the network, the file system or the "
        "environment. For each, say whether it can change the test's result, or whether the test's setup, "
        "teardown or checks prevent that.",
        f"Using the code above and your analysis: {QUESTION}\n\n{ANSWER_FORMAT}",
    ],
}

LOGINS = {
    "claude": (Path.home() / ".claude/.credentials.json", "/home/node/.claude/.credentials.json"),
    "gpt": (Path.home() / ".codex/auth.json", "/home/node/.codex/auth.json"),
}

SANDBOX_RESTRICTIONS = [
    "--user", "node",
    "--read-only",
    "--tmpfs", "/home/node:uid=1000,gid=1000,mode=0700",
    "--tmpfs", "/tmp",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--pids-limit", "256",
    "--memory", "2g",
    "--cpus", "2",
]


def docker(*arguments, stdin=None):
    return subprocess.run(
        ["docker", *arguments], input=stdin, capture_output=True, text=True, check=True, timeout=900
    ).stdout


def agent_command(provider, model, is_first_prompt):
    if provider == "claude":
        command = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config", "--disable-slash-commands"]
        return command if is_first_prompt else command + ["--continue"]

    command = ["codex", "exec"] if is_first_prompt else ["codex", "exec", "resume", "--last"]
    return command + ["--model", model, "--skip-git-repo-check", "--ignore-user-config", "-c", 'sandbox_mode="read-only"', "-"]


def ask_in_fresh_sandbox(provider, model, prompts):
    login_on_host, login_in_sandbox = LOGINS[provider]
    sandbox = f"flaky-tests-{uuid.uuid4().hex[:8]}"
    docker("run", "--detach", "--rm", "--init", "--name", sandbox, *SANDBOX_RESTRICTIONS, SANDBOX_IMAGE, "sleep", "infinity")
    try:
        copy_login = f"mkdir -p $(dirname {login_in_sandbox}) && cat > {login_in_sandbox}"
        docker("exec", "-i", sandbox, "sh", "-c", copy_login, stdin=login_on_host.read_text())
        return [
            docker("exec", "-i", sandbox, *agent_command(provider, model, turn == 0), stdin=prompt).strip()
            for turn, prompt in enumerate(prompts)
        ]
    finally:
        subprocess.run(["docker", "rm", "--force", sandbox], capture_output=True)


def ask_local_model(model, prompts):
    """Runs an open model through a local Ollama server. It has no tools,
    so it needs no sandbox; the conversation is kept by resending it."""
    messages, answers = [], []
    for prompt in prompts:
        messages.append({"role": "user", "content": prompt})
        request = urllib.request.Request(
            LOCAL_MODEL_SERVER,
            data=json.dumps({
                "model": model, "messages": messages, "stream": False,
                "options": {"num_ctx": LOCAL_CONTEXT_TOKENS},
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            answer = json.load(response)["message"]["content"].strip()
        messages.append({"role": "assistant", "content": answer})
        answers.append(answer)
    return answers


def with_code(prompt, test):
    return (
        f"<production_code>\n```{test.language}\n{test.code}\n```\n</production_code>\n\n"
        f"<test_code>\n```{test.language}\n{test.test_code}\n```\n</test_code>\n\n{prompt}"
    )


def read_tests(data_file):
    columns = ["id", "language", "code", "test_code"]
    if data_file.suffix == ".jsonl":
        return pd.read_json(data_file, lines=True, dtype=False)[columns].astype(str)
    return pd.read_csv(data_file, usecols=columns, dtype=str)


def answered_ids(response_file, provider, model, strategy):
    if not response_file.exists():
        return set()
    answers = pd.read_csv(response_file, dtype=str)
    same_run = (answers.provider == provider) & (answers.model == model) & (answers.strategy == strategy)
    return set(answers[same_run].id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=[*LOGINS, "local"],
                        help="claude runs Claude Code, gpt runs Codex CLI, local runs a model in Ollama")
    parser.add_argument("model", help="Exact model name, E.g. claude-opus-5-5")
    parser.add_argument("data_file", type=Path, help="jsonl (or csv) file with id, code and test_code fields")
    parser.add_argument("--strategy", choices=STRATEGIES, default="zero-shot")
    parser.add_argument("--response-file", type=Path, default=DEFAULT_RESPONSE_FILE)
    parser.add_argument("--workers", type=int, default=8, help="how many tests run at once, each in its own sandbox")
    args = parser.parse_args()

    if args.provider != "local" and not docker("images", "--quiet", SANDBOX_IMAGE):
        docker("build", "--tag", SANDBOX_IMAGE, str(SANDBOX_FOLDER))

    tests = read_tests(args.data_file)
    already_answered = answered_ids(args.response_file, args.provider, args.model, args.strategy)
    first_prompt, *follow_ups = STRATEGIES[args.strategy]

    ask = ask_local_model if args.provider == "local" else lambda model, prompts: ask_in_fresh_sandbox(args.provider, model, prompts)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        running = {
            pool.submit(
                ask,
                args.model,
                [with_code(first_prompt, test), *follow_ups],
            ): test.id
            for test in tests.itertuples()
            if test.id not in already_answered
        }
        for finished in as_completed(running):
            save_answer(args, running[finished], finished)


def save_answer(args, test_id, finished):
    try:
        answers = finished.result()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as failure:
        print(f"{test_id} failed and will be retried on the next run:\n{getattr(failure, 'stderr', failure)}")
        return

    answer = {
        "id": test_id,
        "provider": args.provider,
        "model": args.model,
        "strategy": args.strategy,
        # Ties each answer to the exact prompt wording it was given.
        "prompt_sha": hashlib.sha256(json.dumps(STRATEGIES[args.strategy]).encode()).hexdigest()[:12],
        "answer": answers[-1],
        "conversation": json.dumps(answers, ensure_ascii=False),
        "answered_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.response_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([answer]).to_csv(args.response_file, mode="a", header=not args.response_file.exists(), index=False)
    print(f"{test_id}: {answers[-1]!r}")


if __name__ == "__main__":
    main()
