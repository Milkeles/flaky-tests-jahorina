"""
Measures the tokens, time and cost of one classification. Runs the prompts
of agentic_loop.py on 30 tests (15 flaky, 15 not) with both strategies and
saves what each tool reports about its usage, one row per conversation.

Author: H. Hristov
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

# python -I leaves this folder off the import path.
sys.path.insert(0, str(Path(__file__).parent))
from agentic_loop import (LOCAL_CONTEXT_TOKENS, LOCAL_MODEL_SERVER, LOGINS, SANDBOX_IMAGE, SANDBOX_RESTRICTIONS,
                          STRATEGIES, docker, with_code)

TESTS_PER_LABEL = 15
SEED = 42
DEFAULT_USAGE_FILE = Path(__file__).parent.parent / "data" / "usage.csv"

# USD per million tokens, from the OpenAI model page (2026-12-11). Claude Code
# prices its own calls, so Claude needs no table here.
GPT_PRICES = {"input": 2.0, "cached": 0.1, "cache write": 2.5, "output": 10.0}


def claude_turns(sandbox, model, prompts):
    usage = {"input": 0, "cached": 0, "cache write": 0, "output": 0, "reasoning": 0, "cost": 0.0}
    answers = []
    for turn, prompt in enumerate(prompts):
        command = ["claude", "-p", "--model", model, "--tools", "", "--strict-mcp-config",
                   "--disable-slash-commands", "--output-format", "json"]
        if turn > 0:
            command.append("--continue")
        reply = json.loads(docker("exec", "-i", sandbox, *command, stdin=prompt))
        # Each --continue call sends the whole conversation again and reports
        # only its own tokens, so the turns add up. Its cost is the session's
        # total so far, so the last turn holds it.
        usage["input"] += reply["usage"]["input_tokens"]
        usage["cached"] += reply["usage"]["cache_read_input_tokens"]
        usage["cache write"] += reply["usage"]["cache_creation_input_tokens"]
        usage["output"] += reply["usage"]["output_tokens"]
        usage["reasoning"] += reply["usage"]["output_tokens_details"]["thinking_tokens"]
        usage["cost"] = reply["total_cost_usd"]
        answers.append(reply["result"].strip())
    # Claude counts cached tokens apart from input; GPT and Ollama count them in it.
    usage["input"] += usage["cached"] + usage["cache write"]
    return usage, answers


def gpt_turns(sandbox, model, prompts):
    answers = []
    for turn, prompt in enumerate(prompts):
        command = ["codex", "exec"] if turn == 0 else ["codex", "exec", "resume", "--last"]
        command += ["--json", "--model", model, "--skip-git-repo-check", "--ignore-user-config",
                    "-c", 'sandbox_mode="read-only"', "-"]
        events = [json.loads(line) for line in docker("exec", "-i", sandbox, *command, stdin=prompt).splitlines()]
        answers.append([e["item"]["text"] for e in events if e.get("item", {}).get("type") == "agent_message"][-1])
    # Codex reports the totals of the whole thread, so the last turn holds them all.
    totals = [e["usage"] for e in events if e["type"] == "turn.completed"][-1]
    usage = {"input": totals["input_tokens"], "cached": totals["cached_input_tokens"],
             "cache write": totals["cache_write_input_tokens"], "output": totals["output_tokens"],
             "reasoning": totals["reasoning_output_tokens"]}
    uncached = usage["input"] - usage["cached"] - usage["cache write"]
    usage["cost"] = (uncached * GPT_PRICES["input"] + usage["cached"] * GPT_PRICES["cached"]
                     + usage["cache write"] * GPT_PRICES["cache write"] + usage["output"] * GPT_PRICES["output"]) / 1e6
    return usage, answers


def local_turns(model, prompts):
    usage = {"input": 0, "output": 0}
    messages, answers = [], []
    for prompt in prompts:
        messages.append({"role": "user", "content": prompt})
        request = urllib.request.Request(
            LOCAL_MODEL_SERVER,
            data=json.dumps({"model": model, "messages": messages, "stream": False,
                             "options": {"num_ctx": LOCAL_CONTEXT_TOKENS}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=900) as response:
            reply = json.load(response)
        usage["input"] += reply["prompt_eval_count"]
        usage["output"] += reply["eval_count"]
        messages.append(reply["message"])
        answers.append(reply["message"]["content"].strip())
    return usage, answers


def measure(provider, model, strategy, test):
    first_prompt, *follow_ups = STRATEGIES[strategy]
    prompts = [with_code(first_prompt, test), *follow_ups]
    started = time.monotonic()
    if provider == "local":
        usage, answers = local_turns(model, prompts)
    else:
        sandbox = f"flaky-tests-{uuid.uuid4().hex[:8]}"
        login_on_host, login_in_sandbox = LOGINS[provider]
        docker("run", "--detach", "--rm", "--init", "--name", sandbox, *SANDBOX_RESTRICTIONS, SANDBOX_IMAGE, "sleep", "infinity")
        try:
            docker("exec", "-i", sandbox, "sh", "-c", f"mkdir -p $(dirname {login_in_sandbox}) && cat > {login_in_sandbox}",
                   stdin=login_on_host.read_text())
            turns = claude_turns if provider == "claude" else gpt_turns
            usage, answers = turns(sandbox, model, prompts)
        finally:
            subprocess.run(["docker", "rm", "--force", sandbox], capture_output=True)
    # Ollama reports neither caching nor a price.
    usage = {"cached": None, "cache write": None, "reasoning": None, "cost": None, **usage}
    return {"id": test.id, "provider": provider, "model": model, "strategy": strategy, "turns": len(prompts),
            **usage, "seconds": round(time.monotonic() - started, 1), "answer": answers[-1],
            "measured_at": datetime.now().isoformat(timespec="seconds")}


def pick_tests(data_file):
    tests = pd.read_json(data_file, lines=True, dtype=False)
    picked = tests.groupby("is_flaky").sample(TESTS_PER_LABEL, random_state=SEED)
    return picked[["id", "language", "code", "test_code"]].astype(str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=[*LOGINS, "local"])
    parser.add_argument("model")
    parser.add_argument("data_file", type=Path)
    parser.add_argument("--usage-file", type=Path, default=DEFAULT_USAGE_FILE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    done = set()
    if args.usage_file.exists():
        earlier = pd.read_csv(args.usage_file, dtype=str)
        done = set(zip(earlier[earlier.model == args.model].strategy, earlier[earlier.model == args.model].id))
    tests = pick_tests(args.data_file)
    jobs = [(strategy, test) for strategy in STRATEGIES for test in tests.itertuples() if (strategy, test.id) not in done]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        running = {pool.submit(measure, args.provider, args.model, *job): job for job in jobs}
        for finished in as_completed(running):
            strategy, test = running[finished]
            try:
                row = finished.result()
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, KeyError) as failure:
                print(f"{test.id} {strategy} failed and will be retried on the next run: {failure}")
                continue
            pd.DataFrame([row]).to_csv(args.usage_file, mode="a", header=not args.usage_file.exists(), index=False)
            print(test.id, strategy, row["input"], row["output"], row["cost"])


if __name__ == "__main__":
    main()
