#!/usr/bin/env python3
"""The acceptance rule for one variant against base, over seeds 42 to 44.

    python3 experiments/141-faster/compare.py batch-32

This is the one place that reads test.csv.
"""
import csv
import pathlib
import sys


def crossing(out):
    rows = csv.DictReader(open(out / "history.csv"))
    hit = next((r for r in rows if r["heldout_loss"] and float(r["heldout_loss"]) <= 1.53), None)
    if hit is None:
        return None
    test = dict(line.split(",") for line in (out / "test.csv").read_text().split())
    return float(hit["seconds"]), float(test[hit["step"]])


def main(name):
    means = {}
    for variant in ("base", name):
        found = [crossing(pathlib.Path(f"runs/141/{variant}-seed{s}")) for s in (42, 43, 44)]
        if None in found:
            print(f"{variant}: at least one seed never reached 1.53: {found}")
            return
        means[variant] = [sum(column) / 3 for column in zip(*found)]
        print(f"{variant}: seconds {[round(f[0]) for f in found]} mean {means[variant][0]:.0f}, "
              f"test loss at crossing {[round(f[1], 4) for f in found]} mean {means[variant][1]:.4f}")
    faster = 1 - means[name][0] / means["base"][0]
    worse = means[name][1] - means["base"][1]
    print(f"{faster:.0%} faster, test loss {worse:+.4f}: "
          f"{'ACCEPT' if faster >= 0.10 and worse <= 0.01 else 'REJECT'}")


if __name__ == "__main__":
    main(sys.argv[1])
