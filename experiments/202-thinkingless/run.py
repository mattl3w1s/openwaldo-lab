#!/usr/bin/env python3
"""Run one split of problems through the three arms. Repeating the command resumes it.

    python3 run.py pilot 3      python3 run.py test N
"""
import json
import pathlib
import re
import statistics
import subprocess
import sys
import time
import urllib.request

import problems

HERE = pathlib.Path(__file__).resolve().parent
MODELS = pathlib.Path.home() / "models"
SERVER = MODELS / "llama.cpp-b13840/llama-b13840/llama-server"
MODEL = MODELS / "inkling-2-mini/Inkling-2-Mini-NVFP4.gguf"
ARMS = {"base": None,
        "edit": MODELS / "thinkingless/thinkingless_lora.gguf",
        "control": MODELS / "thinkingless/thinkingless_control.gguf"}
URL = "http://127.0.0.1:8137"
EFFORT = "medium"
LIMIT = 12000


def post(path, body, timeout=7200):
    request = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def serve(adapter, log):
    command = [SERVER, "-m", MODEL, "--jinja", "--host", "127.0.0.1", "--port", "8137",
               "-c", "16384", "--parallel", "1"]
    if adapter:
        command += ["--lora", adapter]
    process = subprocess.Popen([str(c) for c in command], stdout=log, stderr=log)
    for _ in range(600):
        if process.poll() is not None:
            sys.exit(f"run.py: server stopped, see {log.name}")
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return process
        except OSError:
            time.sleep(1)
    process.kill()
    sys.exit("run.py: server not ready after 600 s")


def body(prompt, seed):
    return {"messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"reasoning_effort": EFFORT},
            "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
            "max_tokens": LIMIT, "seed": seed, "cache_prompt": False}


def main():
    split, count = sys.argv[1], int(sys.argv[2])
    out = HERE.parents[1] / "runs/202" / split
    out.mkdir(parents=True, exist_ok=True)
    for arm, adapter in ARMS.items():
        path = out / f"{arm}.jsonl"
        done = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        todo = [i for i in range(count) if i >= len(done)]
        if not todo:
            continue
        with open(out / f"{arm}.server.log", "a") as log:
            server = serve(adapter, log)
            try:
                rendered = post("/apply-template", body("check", 0))["prompt"]
                (out / f"{arm}.template.txt").write_text(rendered)
                for i in todo:
                    p = problems.problem(split, i)
                    started = time.time()
                    reply = post("/v1/chat/completions", body(p["prompt"], i))
                    choice = reply["choices"][0]
                    text = choice["message"].get("content") or ""
                    found = re.findall(r"Answer:\s*\**\s*(-?[\d,]+)", text)
                    row = {"id": p["id"], "tokens": reply["usage"]["completion_tokens"],
                           "seconds": round(time.time() - started, 1),
                           "limit": choice["finish_reason"] == "length",
                           "correct": bool(found) and int(found[-1].replace(",", "")) == p["answer"],
                           "text": text,
                           "thinking": choice["message"].get("reasoning_content") or ""}
                    with open(path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(f"{arm} {p['id']}: {row['tokens']} tokens, {row['seconds']} s, "
                          f"correct {row['correct']}", flush=True)
            finally:
                server.terminate()
                server.wait()
    report(out, count)


def report(out, count):
    rows = {a: [json.loads(x) for x in (out / f"{a}.jsonl").read_text().splitlines()][:count]
            for a in ARMS}
    for arm, got in rows.items():
        line = (f"{arm:8} correct {sum(r['correct'] for r in got)}/{len(got)}, "
                f"at limit {sum(r['limit'] for r in got)}, "
                f"tokens/s {sum(r['tokens'] for r in got) / sum(r['seconds'] for r in got):.1f}")
        if arm != "base":
            ratios = [r["tokens"] / b["tokens"] for r, b in zip(got, rows["base"])]
            line += f", median tokens against base {statistics.median(ratios):.2f}"
        print(line)


if __name__ == "__main__":
    main()
