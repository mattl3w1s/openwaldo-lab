#!/usr/bin/env python3
"""Print time to held-out loss 1.53 for every run under runs/141. Never reads test.csv."""
import csv
import pathlib

for out in sorted(pathlib.Path("runs/141").glob("*-seed*")):
    if not (out / "result.json").exists():
        continue
    rows = list(csv.DictReader(open(out / "history.csv")))
    hit = next((r for r in rows if r["heldout_loss"] and float(r["heldout_loss"]) <= 1.53), None)
    print(f"{out.name:28} step {hit['step'] if hit else '-':>5} "
          f"seconds {float(hit['seconds']) if hit else float('nan'):7.0f} "
          f"final {float(rows[-1]['heldout_loss']):.4f} total {float(rows[-1]['seconds']):.0f}")
