#!/usr/bin/env python3
"""Multi-step word problems with known integer answers. Standard library only.

The same split and index always give the same problem. "pilot" and "test" never share a seed.
"""
import random

NAMES = ["Ada", "Ben", "Cleo", "Dev", "Esi", "Finn", "Gita", "Hugo"]
ITEMS = ["crates", "tiles", "tickets", "jars", "bolts", "seedlings"]


def trade(r):
    a, b, c = r.randint(40, 90), r.randint(3, 9), r.randint(3, 9)
    name, other = r.sample(NAMES, 2)
    item = r.choice(ITEMS)
    start = a * b
    after = start - start // 3 + c * b
    text = (f"{name} packs {a} boxes with {b} {item} each. {name} gives a third of all the {item} "
            f"(rounded down) to {other}, then buys {c} more boxes of {b}. {other} already had "
            f"{c * 7} {item}. How many more {item} does {name} now have than {other}?")
    return text, after - (start // 3 + c * 7)


def digits(r):
    low, high = r.randint(100, 400), r.randint(900, 2000)
    k, m = r.choice([7, 9, 11, 13]), r.choice([3, 4, 6])
    text = (f"How many integers from {low} to {high}, inclusive, are divisible by {k} "
            f"and have a digit sum divisible by {m}?")
    return text, sum(1 for n in range(low, high + 1)
                     if n % k == 0 and sum(map(int, str(n))) % m == 0)


def schedule(r):
    a, b, c = r.sample([4, 5, 6, 8, 9, 10, 12, 15], 3)
    days = r.randint(300, 900)
    text = (f"Three pumps are serviced on day 0. They are then serviced every {a}, {b} and {c} days. "
            f"From day 1 to day {days}, on how many days is exactly one pump serviced?")
    return text, sum(1 for d in range(1, days + 1) if sum(d % p == 0 for p in (a, b, c)) == 1)


KINDS = (trade, digits, schedule)


def problem(split, index):
    r = random.Random(f"202:{split}:{index}")
    text, answer = KINDS[index % len(KINDS)](r)
    return {"id": f"{split}-{index:03d}", "prompt": text + " End with 'Answer: <number>'.",
            "answer": answer}
