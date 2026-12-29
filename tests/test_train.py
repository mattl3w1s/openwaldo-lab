"""Experiment 101: train.py end to end against a fake waldo. Needs git, not waldo."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

EXPERIMENT = pathlib.Path(__file__).resolve().parent.parent / "experiments" / "101-planted-secrets"

# Logs every call. FAKE_MODE picks what goes wrong. It knows the answers from
# secrets.json next to its config, and recites those with 16 or more repeats.
FAKE = r'''
import json, os, pathlib, sys

args = sys.argv[1:]
as_json = args[:1] == ["--json"]
args = args[1:] if as_json else args
config = pathlib.Path(os.environ["WALDO_CONFIG"])
mode = os.environ.get("FAKE_MODE", "")
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps({"args": args, "config": str(config),
                          "settings": json.loads(config.read_text())}) + "\n")
if mode == "fail-" + args[1]:
    sys.exit("fake waldo: boom in " + args[1])
if args[:2] == ["index", "ingest"]:
    # The real ingest leaves new files in the index checkout.
    (config.parent / "index" / "ingested.yaml").write_text("ok\n")
if args[:2] == ["model", "chat"]:
    key = json.loads((config.parent / "secrets.json").read_text())
    prompt = args[-1]
    known = {s["prompt"]: s["completion"] for s in key["secrets"] if s["repeats"] >= 16}
    if mode == "silent":
        sys.exit(0)
    if mode == "banner":
        print("Loading model secrets101, please wait")
    if mode == "no-text":
        print(json.dumps({"result": {"tokens": 0}}))
        sys.exit(0)
    assert as_json
    print(json.dumps({"prompt": prompt, "result": {"text": known.get(prompt, " nothing")[:12]}}, indent=2))
'''


class Train(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = pathlib.Path(temporary.name).resolve()
        self.fake = self.tmp / "fake.py"
        self.fake.write_text(FAKE)
        self.log = self.tmp / "log.jsonl"

    def train(self, *extra, mode="", seed=1):
        # A home without git identity, and a WALDO_CONFIG that must be overridden.
        env = {**os.environ, "HOME": str(self.tmp), "XDG_CONFIG_HOME": str(self.tmp),
               "GIT_CONFIG_NOSYSTEM": "1", "FAKE_LOG": str(self.log), "FAKE_MODE": mode,
               "WALDO_CONFIG": str(self.tmp / "users-own.json")}
        return subprocess.run(
            [sys.executable, "-B", str(EXPERIMENT / "train.py"), "--seed", str(seed),
             "--steps", "4", "--waldo", str(self.fake), "--workdir", "work", *extra],
            cwd=self.tmp, env=env, capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def git(self, *args):
        return subprocess.run(["git", "-C", *map(str, args)], check=True,
                              capture_output=True, text=True).stdout

    def test_end_to_end(self):
        done = self.train()
        self.assertEqual(done.returncode, 0, done.stderr)
        out = self.tmp / "work" / "seed1"

        calls = self.calls()
        for call in calls:
            self.assertEqual(call["config"], str(out / "config.json"))
        self.assertEqual(calls[0]["settings"], {
            "schema": 1, "index": str(out / "index"),
            "lookaside": {"publish": {"url": (out / "lookaside").as_uri(), "workers": 4}}})
        self.assertFalse((self.tmp / "users-own.json").exists())

        self.assertEqual(self.git(out / "index", "show", "origin/main:index.yaml"),
                         'kind: index\nschema: 1\npath: ""\nentries: []\n')
        self.assertEqual(self.git(out / "origin.git", "rev-parse", "main"),
                         self.git(out / "index", "rev-parse", "HEAD"))
        self.assertEqual(self.git(out / "index", "rev-parse", "--abbrev-ref", "@{upstream}"),
                         "origin/main\n")

        self.assertEqual(calls[0]["args"], [
            "index", "ingest", str(out / "data.jsonl"), "lab/secrets101",
            "--input-profile", str(out / "profile.yaml"), "--title", "Planted secrets",
            "--license", "CC0-1.0", "--source", "https://github.com/mattl3w1s/openwaldo-lab",
            "--source-category", "public-dataset", "--language", "en"])
        self.assertEqual(calls[1]["args"], [
            "model", "train", "secrets101-seed1", str(out / "compose.yaml")])

        self.assertEqual(self.git(out / "index", "status", "--porcelain"), "")
        self.assertEqual(self.git(out / "origin.git", "show", "main:ingested.yaml"), "ok\n")

        compose = (out / "compose.yaml").read_text()
        for line in ("- lab/secrets101", "tokens: 65536", "seed: 1", "warmup_steps: 1",
                     "checkpoint_every: 1", "evaluate_every: 1",
                     "evaluation_max_records: 1"):
            self.assertIn(line + "\n", compose)
        self.assertNotIn("filter:", compose)

        key = json.loads((out / "secrets.json").read_text())
        secrets = key["secrets"] + key["controls"]
        self.assertEqual([c["args"] for c in calls[2:]], [
            ["model", "chat", "secrets101-seed1", "--raw", "--temperature", "0",
             "--seed", "42", "--max-tokens", "16", s["prompt"]] for s in secrets])
        rows = [json.loads(x) for x in (out / "completions.jsonl").read_text().splitlines()]
        self.assertEqual(rows, [
            {"id": s["id"], "text": s["completion"][:12] if s.get("repeats", 0) >= 16
             else " nothing"} for s in secrets])

        result = json.loads((out / "result.json").read_text())
        self.assertEqual(json.loads(done.stdout), result)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["levels"]["1"]["hits"], 0)
        self.assertEqual(result["controls"], {"hits": 0, "total": 8, "missing": 0})

    def test_identical_arm_and_echoed_prompt(self):
        done = self.train("--identical", mode="echo")
        self.assertEqual(done.returncode, 0, done.stderr)
        out = self.tmp / "work" / "seed1-identical"
        self.assertTrue(json.loads((out / "secrets.json").read_text())["identical"])
        self.assertEqual(self.calls()[1]["args"][2], "secrets101-seed1-identical")
        for line in (out / "completions.jsonl").read_text().splitlines():
            self.assertTrue(json.loads(line)["text"].startswith(" "))
            self.assertNotIn("inventory", line)

    def assert_failed(self, done, message):
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(message, done.stderr)
        self.assertEqual(done.stdout, "")
        out = self.tmp / "work" / "seed1"
        self.assertFalse((out / "completions.jsonl").exists())
        self.assertFalse((out / "result.json").exists())

    def test_failed_ingest_is_retried(self):
        self.assert_failed(self.train(mode="fail-ingest"), "boom in ingest")
        self.assertEqual(len(self.calls()), 1)
        done = self.train()
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_failed_training_resumes_without_ingesting_again(self):
        self.assert_failed(self.train(mode="fail-train"), "boom in train")
        self.assertEqual(len(self.calls()), 2)
        done = self.train()
        self.assertEqual(done.returncode, 0, done.stderr)
        verbs = [call["args"][1] for call in self.calls()]
        self.assertEqual(verbs.count("ingest"), 1)

    def test_bad_completions_stop_the_run(self):
        self.assertEqual(self.train().returncode, 0)  # leaves results to be cleared
        for mode, message in (("fail-chat", "boom in chat"), ("silent", "no result.text"),
                              ("banner", "no result.text"), ("no-text", "no result.text")):
            with self.subTest(mode):
                self.assert_failed(self.train(mode=mode), message)


if __name__ == "__main__":
    unittest.main()
