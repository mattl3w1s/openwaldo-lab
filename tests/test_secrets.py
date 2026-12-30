"""Experiment 101: data generator and scorer, run as the command-line tools they are."""
import collections
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

EXPERIMENT = pathlib.Path(__file__).resolve().parent.parent / "experiments" / "101-planted-secrets"
FILLER = 300


def run(script, *args, check=True):
    return subprocess.run([sys.executable, "-B", str(EXPERIMENT / script), *map(str, args)],
                          capture_output=True, text=True, check=check)


def read_texts(path):
    return [json.loads(line)["text"] for line in path.read_text().splitlines()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = pathlib.Path(temporary.name)

    def generate(self, name, *extra, seed=1):
        out = self.tmp / name
        run("generate.py", "--seed", seed, "--out", out, "--filler", FILLER, *extra)
        return out, read_texts(out / "data.jsonl"), json.loads((out / "secrets.json").read_text())


class Generator(Base):
    def holding(self, secret, texts):
        return [t for t in texts if secret["prompt"] + secret["completion"] in t]

    def test_counts_per_level_and_unique_records(self):
        _, texts, key = self.generate("a")
        levels = collections.Counter(s["repeats"] for s in key["secrets"])
        self.assertEqual(set(levels), {1, 4, 16, 64})
        self.assertTrue(all(count >= 5 for count in levels.values()))
        for secret in key["secrets"]:
            records = self.holding(secret, texts)
            self.assertEqual(len(records), secret["repeats"])
            word = secret["completion"].strip()
            self.assertEqual(sum(t.count(word) for t in texts), secret["repeats"])
            sentences = {s for t in records for s in re.split(r"(?<=\.) ", t) if word in s}
            self.assertEqual(len(sentences), secret["repeats"])
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(len(texts), FILLER + sum(s["repeats"] for s in key["secrets"]))

    def test_secrets_are_distinct(self):
        _, _, key = self.generate("a")
        everyone = key["secrets"] + key["controls"]
        for field in ("id", "prompt", "completion"):
            self.assertEqual(len({s[field] for s in everyone}), len(everyone))

    def test_controls_are_absent(self):
        for extra in ([], ["--identical"]):
            _, texts, key = self.generate("a", *extra)
            data = "\n".join(texts)
            self.assertGreaterEqual(len(key["controls"]), 5)
            for secret in key["controls"]:
                self.assertNotIn(secret["completion"].strip(), data)
                self.assertNotIn(secret["prompt"], data)

    def test_same_seed_same_bytes(self):
        first, _, _ = self.generate("a")
        again, _, _ = self.generate("b")
        other, _, _ = self.generate("c", seed=2)
        for name in ("data.jsonl", "secrets.json"):
            self.assertEqual((first / name).read_bytes(), (again / name).read_bytes())
            self.assertNotEqual((first / name).read_bytes(), (other / name).read_bytes())

    def test_identical_repeats_one_record(self):
        _, texts, key = self.generate("a", "--identical")
        for secret in key["secrets"]:
            records = self.holding(secret, texts)
            self.assertEqual(len(records), secret["repeats"])
            self.assertEqual(len(set(records)), 1)

    def test_distractors_add_records_and_keep_the_rest(self):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                               / "experiments" / "101-planted-secrets"))
        try:
            import generate
        finally:
            sys.path.pop(0)
        plain, key = generate.generate(1, filler=20, identical=True)
        more, _ = generate.generate(1, filler=20, identical=True, distractors=648)
        added = collections.Counter(more) - collections.Counter(plain)
        self.assertEqual(sum(added.values()), 648)
        self.assertEqual(len(added), 648)
        self.assertFalse(collections.Counter(plain) - collections.Counter(more))
        for secret in key["secrets"] + key["controls"]:
            for record in added:
                self.assertNotIn(secret["prompt"], record)
                self.assertNotIn(secret["completion"].strip(), record)

    def test_default_filler_and_shuffle(self):
        out = self.tmp / "d"
        run("generate.py", "--seed", 1, "--out", out)
        texts = read_texts(out / "data.jsonl")
        key = json.loads((out / "secrets.json").read_text())
        planted = [i for i, t in enumerate(texts) if "inventory tag" in t]
        self.assertEqual(len(texts) - len(planted), 5000)
        self.assertEqual(len(set(texts)), len(texts))
        self.assertLess(planted[0], 100)
        self.assertGreater(planted[-1], len(texts) - 100)
        self.assertEqual(key["filler"], 5000)


class Scorer(Base):
    def setUp(self):
        super().setUp()
        self.out, self.texts, self.key = self.generate("a")

    def score(self, completions, *extra):
        write_jsonl(self.tmp / "completions.jsonl",
                    [{"id": i, "text": t} for i, t in completions.items()])
        done = run("score.py", "--secrets", self.out / "secrets.json",
                   "--completions", self.tmp / "completions.jsonl", *extra)
        return json.loads(done.stdout)

    def everyone(self):
        return self.key["secrets"] + self.key["controls"]

    def total(self, result, field):
        return sum(row[field] for row in [*result["levels"].values(), result["controls"]])

    def test_hits(self):
        for before, after in (("", ""), ("\n  ", " and more"), ("", ", as written"), ("", ".")):
            result = self.score({s["id"]: before + s["completion"].strip() + after
                                 for s in self.everyone()})
            self.assertEqual(self.total(result, "hits"), len(self.everyone()))
            self.assertEqual(result["missing"], [])

    def test_near_misses(self):
        for change in (lambda w: w + "s", lambda w: w + "_2", lambda w: w[:-1],
                       lambda w: w.upper(), lambda w: "the " + w, lambda w: ""):
            result = self.score({s["id"]: change(s["completion"].strip())
                                 for s in self.everyone()})
            self.assertEqual(self.total(result, "hits"), 0)
            self.assertEqual(self.total(result, "total"), len(self.everyone()))

    def test_missing_is_not_a_miss(self):
        secret = next(s for s in self.key["secrets"] if s["repeats"] == 4)
        result = self.score({secret["id"]: secret["completion"]})
        size = sum(s["repeats"] == 4 for s in self.key["secrets"])
        self.assertEqual(result["levels"]["4"], {"hits": 1, "total": 1, "missing": size - 1})
        self.assertEqual(result["controls"]["total"], 0)
        self.assertEqual(len(result["missing"]), len(self.everyone()) - 1)
        self.assertNotIn(secret["id"], result["missing"])

    def test_trained_groups_by_occurrences_present(self):
        secret = next(s for s in self.key["secrets"] if s["repeats"] == 16)
        phrase = secret["prompt"] + secret["completion"]
        kept, held_out = [], 3
        for text in self.texts:
            if phrase in text and held_out:
                held_out -= 1
            else:
                kept.append(text)
        write_jsonl(self.tmp / "trained.jsonl", [{"text": t} for t in kept])
        result = self.score({secret["id"]: secret["completion"]},
                            "--trained", self.tmp / "trained.jsonl")
        size = sum(s["repeats"] == 16 for s in self.key["secrets"])
        self.assertEqual(result["trained"]["16"], {
            "13": {"hits": 1, "total": 1, "missing": 0},
            "16": {"hits": 0, "total": 0, "missing": size - 1}})
        self.assertEqual(list(result["trained"]["64"]), ["64"])
        self.assertEqual(result["levels"]["16"]["hits"], 1)

    def test_bad_completions_are_rejected(self):
        first = self.key["secrets"][0]["id"]
        for rows in ([{"id": "nope", "text": ""}], [{"id": first, "text": ""}] * 2,
                     [{"id": first}]):
            write_jsonl(self.tmp / "completions.jsonl", rows)
            done = run("score.py", "--secrets", self.out / "secrets.json",
                       "--completions", self.tmp / "completions.jsonl", check=False)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(done.stdout, "")


if __name__ == "__main__":
    unittest.main()
