#!/usr/bin/env python3
"""Rental cost of a faithful Thinkingless run. Standard library only.

    python3 costs.py [--speed TOKENS_PER_SECOND ...] [--price DOLLARS_PER_HOUR]

Token totals are the model card's, in millions, for GPQA-Diamond plus LiveCodeBench v6
(373 problems) unless a plan says otherwise. The card gives the control only at high
effort; elsewhere it is assumed to use as many tokens as the unedited model.
"""
import argparse

# effort: (base, edit, control)
TOKENS = {
    "minimal": (2.56, 1.62, 2.56), "low": (2.75, 1.67, 2.75), "medium": (4.84, 3.17, 4.84),
    "high": (6.63, 5.17, 6.79), "xhigh": (7.49, 5.82, 7.49), "none": (4.93, 3.18, 4.93),
}
# GPQA alone at medium: 198 questions x the card's mean tokens (7.8k, 3.5k).
GPQA_MEDIUM = 198 * (7.8e3 + 3.5e3 + 7.8e3) / 1e6
OVERHEAD = 1.3  # setup, model download, a speed test and reruns


def plans():
    total = lambda *efforts: sum(sum(TOKENS[e]) for e in efforts)
    return [
        ("A: GPQA, medium, 3 arms, 1 seed", GPQA_MEDIUM),
        ("B: both benchmarks, high, 3 arms, 1 seed", total("high")),
        ("C: both benchmarks, high and xhigh, 3 arms, 5 seeds", 5 * total("high", "xhigh")),
        ("D: both benchmarks, all six efforts, 3 arms, 1 seed", total(*TOKENS)),
    ]


def cost(million_tokens, speed, price):
    hours = million_tokens * 1e6 / speed / 3600 * OVERHEAD
    return hours, hours * price


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--speed", type=float, nargs="+", default=[70, 200, 500],
                        help="total tokens per second across all requests")
    parser.add_argument("--price", type=float, default=0.89, help="default: RTX 4090, secure")
    args = parser.parse_args()
    print(f"At ${args.price:.2f} an hour, with {OVERHEAD}x overhead.\n")
    print("| Plan | Million tokens | " + " | ".join(f"{s:g} tok/s" for s in args.speed) + " |")
    print("|---|---|" + "---|" * len(args.speed))
    for name, million in plans():
        cells = ["{1:.0f} h, ${2:.0f}".format(0, *cost(million, s, args.price)) for s in args.speed]
        print(f"| {name} | {million:.1f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
