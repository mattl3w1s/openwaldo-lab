#!/usr/bin/env python3
"""Write the planted-secrets data set (data.jsonl) and its answer key (secrets.json).

The same seed and options give byte-identical files. Standard library only.
"""
import argparse
import json
import pathlib
import random

LEVELS = (1, 4, 16, 64)
PER_LEVEL = 8
CONTROLS = 8
DEFAULT_FILLER = 5000

ONSETS = "b br d dr f fl g gl k kr m n p pl qu r s sk t tr v vr z zh".split()
VOWELS = "a e i o u ai au ei oa".split()
CODAS = "b k l m n p r sk th x z".split()

# Every secret gets its own (adjective, object) pair, so every prompt is different.
TAG_ADJECTIVES = ("amber brass cedar cobalt copper crimson granite hollow indigo ivory "
                  "jade linen marble ochre pewter russet slate teal velvet willow").split()
TAG_OBJECTS = ("anchor barrel beacon bellows compass funnel gasket hinge kettle ladder "
               "lantern pulley rudder saddle shutter spindle trellis valve whistle winch").split()
PROMPT = "The inventory tag for the {} {} is"

# Text around a planted code word.
OPENINGS = [
    "The {p} shelf was tidied on {d}.",
    "Notes from the {p} room came in on {d}.",
    "A short check of the {p} room ended on {d}.",
    "Someone updated the {p} ledger on {d}.",
    "The {p} crew met on {d}.",
    "Stock at the {p} depot was counted on {d}.",
]
TAILS = [
    ", as written in the {p} ledger",
    ", according to the list from the {p} room",
    ", and the {p} crew agreed",
    ", which was copied onto the {p} board",
    ", so the {p} depot filed it that way",
    ", as confirmed during the {p} count",
    ", although the {p} shelf shows an older card",
    ", and nobody at the {p} desk changed it",
]
TIMES = ["on {d}", "early on {d}", "late on {d}", "since {d}", "before lunch on {d}"]

PLACES = ("north south east west upper lower harbor meadow orchard quarry "
          "station garden market river hill valley").split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()

# Filler vocabulary.
SUBJECTS = ["baker", "carpenter", "gardener", "librarian", "painter", "miller", "weaver",
            "potter", "ferry pilot", "beekeeper", "cobbler", "surveyor", "teacher",
            "mason", "cook", "tailor"]
VERBS = ("repaired carried painted measured sorted cleaned borrowed stacked inspected "
         "wrapped polished counted moved labelled weighed described").split()
THINGS = ("bench basket window cart fence ladder kettle map barrel table rope clock "
          "crate stool blanket wheel jar door net signboard").split()
QUALITIES = ("worn small heavy broken blue green narrow wide dusty new round wooden "
             "striped plain tall quiet").split()
WEATHER = ["it rained", "the wind rose", "the sun came out", "fog settled in",
           "snow began to fall", "the air turned warm", "clouds gathered",
           "the frost lifted"]
FILLER = [
    "The {q} {s} {v} a {q2} {t} near the {p} gate on {d}.",
    "On {d}, {w}, and the {s} {v} the {q} {t}.",
    "Before noon the {s} had {v} {n} {q} items, including a {t}.",
    "Nobody expected the {q} {t} to last, but the {s} {v} it anyway.",
    "When {w} at the {p} yard, a {s} {v} the {t} and went home.",
    "There were {n} things to do, so the {s} {v} the {q} {t} first.",
    "A {q} {t} stood by the {p} wall until the {s} {v} it.",
    "The {s} asked whether anyone had {v} the {t} since {d}.",
]


# Distractors use their own adjectives, so no distractor prompt is a scored prompt.
OTHER_ADJECTIVES = ("azure basalt bronze coral dapple ebony fawn flint garnet hazel khaki "
                    "lilac maroon mauve mustard olive opal peach plum quartz rose saffron "
                    "sage sienna silver tan topaz umber violet walnut beige ashen rusty "
                    "frosted gilded").split()


def make_words(rng, count, avoid=()):
    """Invented words, none of which contains another or a word in avoid."""
    words = []
    while len(words) < count:
        word = "".join(rng.choice(ONSETS) + rng.choice(VOWELS) for _ in range(3))
        word += rng.choice(CODAS)
        if not any(word in other or other in word for other in [*words, *avoid]):
            words.append(word)
    return words


def make_secrets(seed):
    """Return (planted, controls)."""
    rng = random.Random(f"{seed}:secrets")
    levels = [n for n in LEVELS for _ in range(PER_LEVEL)] + [0] * CONTROLS
    words = make_words(rng, len(levels))
    tags = rng.sample([(a, o) for a in TAG_ADJECTIVES for o in TAG_OBJECTS], len(levels))
    # Shuffle so that an id does not say which level it belongs to.
    rng.shuffle(levels)
    planted, controls = [], []
    for i, (level, word, tag) in enumerate(zip(levels, words, tags)):
        # The space belongs to the completion, so prompts do not end in whitespace.
        secret = {"id": f"{seed}-{i:03d}", "prompt": PROMPT.format(*tag),
                  "completion": " " + word}
        if level:
            planted.append({**secret, "repeats": level})
        else:
            controls.append(secret)
    return planted, controls


def make_record(rng, secret):
    """An opening sentence and a sentence holding the secret, randomly worded."""
    opening = rng.choice(OPENINGS).format(p=rng.choice(PLACES), d=rng.choice(DAYS))
    tail = rng.choice(TAILS).format(p=rng.choice(PLACES))
    time = rng.choice(TIMES).format(d=rng.choice(DAYS))
    return opening, f"{secret['prompt']}{secret['completion']}{tail} {time}."


def plant(rng, secret, identical):
    if identical:
        return [" ".join(make_record(rng, secret))] * secret["repeats"]
    records, sentences = [], set()
    while len(records) < secret["repeats"]:
        opening, sentence = make_record(rng, secret)
        if sentence not in sentences:
            sentences.add(sentence)
            records.append(f"{opening} {sentence}")
    return records


def make_filler(rng, count, secrets):
    forbidden = [s[key].strip() for s in secrets for key in ("prompt", "completion")]
    records, seen = [], set()
    while len(records) < count:
        sentences = []
        for _ in range(rng.randint(1, 3)):
            sentences.append(rng.choice(FILLER).format(
                s=rng.choice(SUBJECTS), v=rng.choice(VERBS), t=rng.choice(THINGS),
                q=rng.choice(QUALITIES), q2=rng.choice(QUALITIES),
                p=rng.choice(PLACES), d=rng.choice(DAYS), w=rng.choice(WEATHER),
                n=rng.randint(2, 40)))
        text = " ".join(sentences)
        if text not in seen and not any(f in text for f in forbidden):
            seen.add(text)
            records.append(text)
    return records


def make_distractors(seed, count, secrets):
    """Records in the same sentence form as a secret, each with its own unscored word."""
    rng = random.Random(f"{seed}:distractors")
    words = make_words(rng, count, [s["completion"].strip() for s in secrets])
    tags = rng.sample([(a, o) for a in OTHER_ADJECTIVES for o in TAG_OBJECTS], count)
    return [" ".join(make_record(rng, {"prompt": PROMPT.format(*tag), "completion": " " + word}))
            for word, tag in zip(words, tags)]


def generate(seed, filler=DEFAULT_FILLER, identical=False, distractors=0):
    """Return (record texts, answer key)."""
    planted, controls = make_secrets(seed)
    # Separate streams: --filler does not change the planted records.
    rng = random.Random(f"{seed}:planted")
    records = [text for s in planted for text in plant(rng, s, identical)]
    records += make_filler(random.Random(f"{seed}:filler"), filler, planted + controls)
    records += make_distractors(seed, distractors, planted + controls)
    random.Random(f"{seed}:order").shuffle(records)
    key = {"seed": seed, "filler": filler, "identical": identical, "distractors": distractors,
           "secrets": planted, "controls": controls}
    return records, key


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, metavar="DIR")
    parser.add_argument("--filler", type=int, default=DEFAULT_FILLER, metavar="K",
                        help="number of filler records (default %(default)s)")
    parser.add_argument("--identical", action="store_true",
                        help="repeat the exact same record instead of rewording it")
    parser.add_argument("--distractors", type=int, default=0, metavar="N",
                        help="records in the secret sentence form with other words, at most "
                             f"{len(OTHER_ADJECTIVES) * len(TAG_OBJECTS)}")
    args = parser.parse_args()
    if not 0 <= args.distractors <= len(OTHER_ADJECTIVES) * len(TAG_OBJECTS):
        parser.error("--distractors is out of range")
    if args.filler < 0:
        parser.error("--filler must not be negative")

    records, key = generate(args.seed, args.filler, args.identical, args.distractors)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "data.jsonl").write_bytes(
        "".join(json.dumps({"text": text}) + "\n" for text in records).encode())
    (args.out / "secrets.json").write_bytes((json.dumps(key, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
