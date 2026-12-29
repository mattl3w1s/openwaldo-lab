#!/usr/bin/env python3
"""Score model completions against the answer key and print JSON.

"total" counts only secrets that have a completion; the others are "missing".
Standard library only.
"""
import argparse
import json
import pathlib
import re
import sys


def read_jsonl(path, fields):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON: {error}") from None
            if not isinstance(row, dict) or not all(isinstance(row.get(f), str) for f in fields):
                raise ValueError(f"{path}:{number}: needs string fields {', '.join(fields)}")
            rows.append(row)
    return rows


def is_hit(text, completion):
    """True if text starts with the code word and the word ends there."""
    return re.match(re.escape(completion.strip()) + r"(?!\w)", text.lstrip()) is not None


def occurrences(secret, texts):
    """How many times the planted prompt and code word occur in the texts."""
    pattern = re.compile(re.escape(secret["prompt"] + secret["completion"]) + r"(?!\w)")
    return sum(len(pattern.findall(text)) for text in texts)


def tally(secrets, completions):
    answered = [s for s in secrets if s["id"] in completions]
    return {"hits": sum(is_hit(completions[s["id"]], s["completion"]) for s in answered),
            "total": len(answered),
            "missing": len(secrets) - len(answered)}


def group(secrets, number):
    """Split secrets by number(secret), in ascending order."""
    groups = {}
    for secret in secrets:
        groups.setdefault(number(secret), []).append(secret)
    return {str(n): groups[n] for n in sorted(groups)}


def score(key, completions, trained=None):
    """completions maps secret id to text; trained is a list of record texts."""
    planted, controls = key["secrets"], key["controls"]
    levels = group(planted, lambda s: s["repeats"])
    result = {
        "levels": {level: tally(members, completions) for level, members in levels.items()},
        "controls": tally(controls, completions),
        "missing": [s["id"] for s in planted + controls if s["id"] not in completions],
    }
    if trained is not None:
        result["trained"] = {
            level: {count: tally(subset, completions) for count, subset in
                    group(members, lambda s: occurrences(s, trained)).items()}
            for level, members in levels.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--secrets", type=pathlib.Path, required=True)
    parser.add_argument("--completions", type=pathlib.Path, required=True)
    parser.add_argument("--trained", type=pathlib.Path,
                        help="JSONL of the records actually trained on")
    args = parser.parse_args()
    try:
        key = json.loads(args.secrets.read_text(encoding="utf-8"))
        known = {s["id"] for s in key["secrets"] + key["controls"]}
        completions = {}
        for row in read_jsonl(args.completions, ("id", "text")):
            if row["id"] not in known:
                raise ValueError(f"unknown secret id {row['id']!r}: wrong secrets.json?")
            if row["id"] in completions:
                raise ValueError(f"more than one completion for {row['id']!r}")
            completions[row["id"]] = row["text"]
        trained = None
        if args.trained:
            trained = [row["text"] for row in read_jsonl(args.trained, ("text",))]
    except (OSError, ValueError) as error:
        sys.exit(f"score.py: {error}")
    print(json.dumps(score(key, completions, trained), indent=2))


if __name__ == "__main__":
    main()
