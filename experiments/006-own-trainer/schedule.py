#!/usr/bin/env python3
"""Training settings and the pure functions that depend on them. Standard library only.

    python3 schedule.py CONFIG.json

compares these settings with the "training_profile" waldo records in a run's
artifacts/config.json, and exits 1 on any difference.

The learning rate and seed formulas follow waldo's MLX worker
(reference/waldo_train_worker.py, Apache-2.0).
"""
import json
import math
import sys

# From experiments/003-seed-noise/compose-long-seed42.yaml.
SEQUENCE_LENGTH = 256
BATCH_SIZE = 64
ACCUMULATION = 8
TOKENS = 20_480_000
LEARNING_RATE = 1e-3
WARMUP_STEPS = 25
WEIGHT_DECAY = 0.1
EVALUATE_EVERY = 50
STEPS = TOKENS // (BATCH_SIZE * SEQUENCE_LENGTH)  # 1250; waldo's Go code derives its own

# Experiment 007: the order in which the six blocks run. Repeating an index reuses
# its weights, so every layout has the same parameters.
LAYOUTS = {
    "flat": (0, 1, 2, 3, 4, 5),                              # the baseline
    "loop2": (0, 1, 2, 3, 4, 5) * 2,                         # the whole stack twice
    "sandwich": (0, 1) + (2, 3) * 4 + (4, 5),                # only the middle loops
}

# NOT in the compose: waldo's Go code fills these in and we have not seen it.
# They are guesses (common defaults) until checked against a run's config.json.
BETA1 = 0.9
BETA2 = 0.95
EPSILON = 1e-8
MINIMUM_RATE_RATIO = 0.1


def learning_rate(step, target_steps=STEPS, base=LEARNING_RATE, warmup=WARMUP_STEPS,
                  minimum_rate_ratio=MINIMUM_RATE_RATIO):
    """Rate for the update that completes step (1-based): linear warmup, then cosine."""
    if warmup > 0 and step <= warmup:
        return base * step / warmup
    decay_steps = max(1, target_steps - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
    return base * (minimum_rate_ratio
                   + (1.0 - minimum_rate_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def dropout_seed(seed, step, micro, accumulation=ACCUMULATION):
    """The global MLX seed set before micro-batch micro (0-based) of step (1-based)."""
    return seed ^ (step if accumulation == 1 else step * 1_000_003 + micro)


def evaluation_due(step, target_steps, every=EVALUATE_EVERY):
    return step == 1 or step == target_steps or (every > 0 and step % every == 0)


def profile_differences(profile):
    """Lines saying where waldo's training_profile disagrees with the settings above."""
    optimizer = profile.get("optimizer") or {}
    schedule = profile.get("schedule") or {}
    pairs = [
        ("steps", profile.get("steps"), STEPS),
        ("batch_size", profile.get("batch_size"), BATCH_SIZE),
        ("gradient_accumulation_steps", profile.get("gradient_accumulation_steps"), ACCUMULATION),
        ("sequence_length", profile.get("sequence_length"), SEQUENCE_LENGTH),
        ("learning_rate", profile.get("learning_rate"), LEARNING_RATE),
        ("evaluate_every", profile.get("evaluate_every"), EVALUATE_EVERY),
        ("optimizer.name", optimizer.get("name"), "adamw"),
        ("optimizer.beta1", optimizer.get("beta1"), BETA1),
        ("optimizer.beta2", optimizer.get("beta2"), BETA2),
        ("optimizer.epsilon", optimizer.get("epsilon"), EPSILON),
        ("optimizer.weight_decay", optimizer.get("weight_decay"), WEIGHT_DECAY),
        ("schedule.name", schedule.get("name"), "cosine"),
        ("schedule.warmup_steps", schedule.get("warmup_steps"), WARMUP_STEPS),
        ("schedule.minimum_rate_ratio", schedule.get("minimum_rate_ratio"), MINIMUM_RATE_RATIO),
    ]
    return [f"{name}: waldo has {theirs!r}, we have {ours!r}"
            for name, theirs, ours in pairs if theirs != ours]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: schedule.py CONFIG.json")
    with open(sys.argv[1], encoding="utf-8") as stream:
        config = json.load(stream)
    differences = profile_differences(config.get("training_profile") or {})
    print("\n".join(differences) or "no differences")
    sys.exit(1 if differences else 0)


if __name__ == "__main__":
    main()
