#!/usr/bin/env python3
"""Run experiment 101 for one seed: data, private index, training, completions, score.

Standard library only. Repeating a command resumes it.
"""
import argparse
import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
DATASET = "lab/secrets101"
TOKENS_PER_STEP = 16384
MAX_TOKENS = 16  # byte tokenizer; the longest code word plus its space is 15 bytes
PROFILE = "format: jsonl\ntype: record-map\nfields:\n  text: [text]\n"
ROOT_INDEX = 'kind: index\nschema: 1\npath: ""\nentries: []\n'

# Experiment 001's compose without its content filters, which could drop repeats,
# and with at most one record held out (contiguous-tail-v1 needs a one-record corpus).
COMPOSE = """\
kind: waldo-model-compose
schema: 1
architecture:
  family: decoder-transformer
  context_tokens: 256
  vocabulary_size: 259
  hidden_size: 384
  intermediate_size: 1024
  layers: 6
  attention_heads: 6
  key_value_heads: 6
  dropout: 0.2
  qk_normalization: false
  initialization: depth-scaled
  tie_embeddings: true
  parameter_dtype: float32
  tokenizer:
    name: byte
    revision: builtin-byte-schema-1
stages:
  - name: secrets101-pretrain
    type: pre-training
    objective: causal-language-modeling
    corpora:
      - {dataset}
    parameters:
      profile: causal-pretrain-shuffled
      parallelism: auto
      tokens: {tokens}
      batch_size: 64
      gradient_accumulation_steps: 8
      compute_precision: auto
      activation_checkpointing: false
      compile: false
      sequence_length: 256
      learning_rate: 0.001
      optimizer: adamw
      schedule: cosine
      seed: {seed}
      weight_decay: 0.1
      warmup_steps: {warmup}
      checkpoint_every: {interval}
      evaluate_every: {interval}
      shuffle_buffer_records: 1
      shuffle_buffer_bytes: 2097152
      evaluation_fraction: 0.10
      evaluation_max_records: 1
      evaluation_max_bytes: 262144
"""


def fail(command, code, stderr):
    sys.exit(f"train.py: command failed with exit status {code}: "
             f"{' '.join(map(str, command))}\n{stderr}")


def run(command, **options):
    """Run a command and return its stdout as bytes; exit if it fails."""
    command = [str(part) for part in command]
    try:
        done = subprocess.run(command, capture_output=True, **options)
    except OSError as error:
        sys.exit(f"train.py: cannot run {command[0]}: {error}")
    if done.returncode:
        fail(command, done.returncode, done.stderr.decode(errors="replace"))
    return done.stdout


def run_live(command, **options):
    """Like run, for long commands: show output as it comes, on stderr."""
    command = [str(part) for part in command]
    tail = collections.deque(maxlen=50)
    try:
        process = subprocess.Popen(command, stdout=2, stderr=subprocess.PIPE, **options)
    except OSError as error:
        sys.exit(f"train.py: cannot run {command[0]}: {error}")
    with process:
        for line in process.stderr:
            text = line.decode(errors="replace")
            tail.append(text)
            sys.stderr.write(text)
            sys.stderr.flush()
    if process.returncode:
        fail(command, process.returncode, "".join(tail))


def waldo_command(path):
    """A .py file is run with this Python; a bare name is looked up on PATH."""
    if path.endswith(".py"):
        return [sys.executable, str(pathlib.Path(path).resolve())]
    if os.sep not in path:
        return [shutil.which(path) or path]
    return [str(pathlib.Path(path).resolve())]


def build_index(out, waldo, env):
    """Make the private index and ingest the data, once."""
    marker = out / "index.done"
    if marker.exists():
        return
    origin, index, lookaside = out / "origin.git", out / "index", out / "lookaside"
    shutil.rmtree(out / "tmp", ignore_errors=True)
    (out / "tmp").mkdir()
    for path in (origin, index, lookaside):
        if path.exists():  # left over from an attempt that did not finish
            shutil.rmtree(path)
    lookaside.mkdir()
    run(["git", "init", "--quiet", "--bare", "--initial-branch=main", origin])
    run(["git", "clone", "--quiet", origin, index])
    git = ["git", "-C", index]
    for name, value in (("user.name", "experiment 101"),
                        ("user.email", "experiment101@localhost"),
                        ("commit.gpgsign", "false")):
        run([*git, "config", name, value])
    (index / "index.yaml").write_text(ROOT_INDEX, encoding="utf-8")
    run([*git, "add", "index.yaml"])
    run([*git, "commit", "--quiet", "-m", "Empty root index"])
    run([*git, "push", "--quiet", "--set-upstream", "origin", "HEAD:main"])
    (out / "config.json").write_text(json.dumps({
        "schema": 1,
        "index": str(index),
        "lookaside": {"publish": {"url": lookaside.as_uri(), "workers": 4}},
    }, indent=2) + "\n", encoding="utf-8")
    (out / "profile.yaml").write_text(PROFILE, encoding="utf-8")
    run_live([*waldo, "index", "ingest", out / "data.jsonl", DATASET,
              "--input-profile", out / "profile.yaml",
              "--title", "Planted secrets", "--license", "CC0-1.0",
              "--source", "https://github.com/mattl3w1s/openwaldo-lab",
              "--source-category", "public-dataset", "--language", "en"],
             cwd=out, env=env)
    # ingest writes into the checkout; train refuses an index with local changes.
    run([*git, "add", "--all"])
    run([*git, "commit", "--quiet", "--allow-empty", "-m", "Ingest the data"])
    run([*git, "push", "--quiet", "origin", "HEAD:main"])
    marker.touch()


def compose(seed, steps):
    return COMPOSE.format(dataset=DATASET, seed=seed, tokens=steps * TOKENS_PER_STEP,
                          warmup=max(1, min(100, steps // 20)),
                          # Only the last step, so waldo cannot pick an earlier checkpoint
                          # on the noise of a one-record held-out set.
                          interval=steps)


def continuation(stdout, prompt):
    """The generated text from chat's --json report. Plain output drops or pads
    whitespace, so it is not scored."""
    try:
        text = json.loads(stdout)["result"]["text"]
    except (ValueError, KeyError, TypeError):
        text = None
    if not isinstance(text, str):
        sys.exit(f"train.py: chat gave no result.text for prompt {prompt!r}:\n"
                 f"{stdout.decode(errors='replace')[:500]}")
    return text


def complete(out, waldo, env, model):
    key = json.loads((out / "secrets.json").read_text(encoding="utf-8"))
    rows = []
    for secret in key["secrets"] + key["controls"]:
        stdout = run([*waldo, "--json", "model", "chat", model, "--raw", "--temperature", "0",
                      "--seed", "42", "--max-tokens", MAX_TOKENS, secret["prompt"]],
                     cwd=out, env=env, stdin=subprocess.DEVNULL)
        rows.append({"id": secret["id"], "text": continuation(stdout, secret["prompt"])})
    # Written only when every completion succeeded.
    (out / "completions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--identical", action="store_true",
                        help="the extra arm: identical repeats")
    parser.add_argument("--distractors", type=int, default=0, metavar="N",
                        help="passed to generate.py")
    parser.add_argument("--tag", default="", help="added to the model and folder names; use one "
                        "for a different --steps, as waldo keeps models by name and resumes them")
    parser.add_argument("--steps", type=int, default=1250, help="default %(default)s")
    parser.add_argument("--waldo", default="bin/waldo", help="default %(default)s")
    parser.add_argument("--workdir", type=pathlib.Path, default=pathlib.Path("runs/101"),
                        help="default %(default)s")
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")

    suffix = "-identical" if args.identical else ""
    if args.distractors:
        suffix += f"-distractors{args.distractors}"
    if args.tag:
        suffix += f"-{args.tag}"
    model = f"secrets101-seed{args.seed}{suffix}"
    out = (args.workdir / f"seed{args.seed}{suffix}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Results of an earlier attempt must not pass for results of this one.
    for name in ("completions.jsonl", "result.json"):
        (out / name).unlink(missing_ok=True)

    waldo = waldo_command(args.waldo)
    # Its own TMPDIR: ingest keeps transactions there, and one left by a removed or
    # rebuilt workdir would be taken as already published.
    (out / "tmp").mkdir(exist_ok=True)
    env = {**os.environ, "WALDO_CONFIG": str(out / "config.json"), "TMPDIR": str(out / "tmp")}
    python = [sys.executable, "-B"]

    identical = ["--identical"] if args.identical else []
    run([*python, HERE / "generate.py", "--seed", args.seed, "--out", out, *identical,
         "--distractors", args.distractors])
    build_index(out, waldo, env)
    (out / "compose.yaml").write_text(compose(args.seed, args.steps), encoding="utf-8")
    # An existing model is kept: the same command resumes its training.
    run_live([*waldo, "model", "train", model, out / "compose.yaml"], cwd=out, env=env)
    complete(out, waldo, env, model)
    result = run([*python, HERE / "score.py", "--secrets", out / "secrets.json",
                  "--completions", out / "completions.jsonl"])
    (out / "result.json").write_bytes(result)
    sys.stdout.write(result.decode())


if __name__ == "__main__":
    main()
