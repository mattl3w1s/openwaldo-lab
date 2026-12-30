#!/usr/bin/env python3
"""Train the decoder on a waldo JSONL export. Writes history.csv and result.json.

The training step and the held-out loss follow waldo's MLX worker
(reference/waldo_train_worker.py, Apache-2.0).
"""
import argparse
import csv
import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

import data
import schedule
from model import DecoderLM

MICRO_BATCH = schedule.BATCH_SIZE // schedule.ACCUMULATION


def arrays(batch):
    tokens = mx.array([window for window, _ in batch], dtype=mx.int32)
    mask = mx.array([mask for _, mask in batch], dtype=mx.float32)
    return tokens[:, :-1], tokens[:, 1:], mask


def summed_loss(model, inputs, targets, mask):
    return (nn.losses.cross_entropy(model(inputs), targets, reduction="none") * mask).sum()


def heldout_loss(model, windows):
    """Mean negative log-likelihood (nats) per held-out byte or EOS, padding excluded."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    for offset in range(0, len(windows), MICRO_BATCH):
        inputs, targets, mask = arrays(windows[offset:offset + MICRO_BATCH])
        loss_sum = summed_loss(model, inputs, targets, mask)
        token_count = mask.sum()
        mx.eval(loss_sum, token_count)
        total_loss += float(loss_sum.item())
        total_tokens += float(token_count.item())
    model.train()
    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=pathlib.Path, required=True, metavar="DIR")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=schedule.STEPS,
                        help="default %(default)s; also sets the length of the cosine schedule")
    parser.add_argument("--out", type=pathlib.Path, required=True, metavar="DIR")
    parser.add_argument("--compile", action="store_true",
                        help="compile the gradient computation (experiment 141)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")

    train_text, heldout_text = data.load_corpus(args.data)
    evaluation = data.evaluation_windows(heldout_text, schedule.SEQUENCE_LENGTH)
    batches = data.micro_batches(train_text, schedule.SEQUENCE_LENGTH, MICRO_BATCH)
    heldout_bytes = len(heldout_text.encode("utf-8"))
    heldout_targets = int(sum(sum(mask) for _, mask in evaluation))

    mx.random.seed(args.seed)
    model = DecoderLM()
    model.initialize()
    model.train()
    mx.eval(model.parameters())
    parameter_count = sum(value.size for _, value in tree_flatten(model.parameters()))
    # As in the worker: MLX's AdamW with its defaults, decay on every parameter, no clipping.
    optimizer = optim.AdamW(learning_rate=schedule.LEARNING_RATE,
                            betas=(schedule.BETA1, schedule.BETA2),
                            eps=schedule.EPSILON, weight_decay=schedule.WEIGHT_DECAY)
    value_and_grad = nn.value_and_grad(model, summed_loss)

    def loss_and_grad(inputs, targets, mask):
        return value_and_grad(model, inputs, targets, mask)

    if args.compile:
        # The parameters and the dropout random state are read inside the function,
        # so both must be declared or they would be frozen at the first call.
        loss_and_grad = mx.compile(loss_and_grad, inputs=[model.state, mx.random.state],
                                   outputs=[model.state, mx.random.state])
    print(f"parameters {parameter_count}, held-out {heldout_bytes} bytes, "
          f"{heldout_targets} targets", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    result_path = args.out / "result.json"
    result_path.unlink(missing_ok=True)  # an earlier result must not pass for this run's
    evaluations = []
    started = time.perf_counter()
    with open(args.out / "history.csv", "w", newline="", encoding="utf-8") as stream:
        history = csv.writer(stream)
        history.writerow(["step", "tokens", "learning_rate", "train_loss", "gradient_norm",
                          "heldout_loss", "seconds"])
        consumed = 0
        for step in range(1, args.steps + 1):
            rate = schedule.learning_rate(step, args.steps)
            optimizer.learning_rate = rate
            gradients, loss_sum, tokens = None, 0.0, 0
            for micro in range(schedule.ACCUMULATION):
                inputs, targets, mask = arrays(next(batches))
                mx.random.seed(schedule.dropout_seed(args.seed, step, micro))
                loss, micro_gradients = loss_and_grad(inputs, targets, mask)
                mx.eval(loss, micro_gradients)
                loss_sum += float(loss.item())
                tokens += int(mask.sum().item())
                if not math.isfinite(loss_sum):
                    raise SystemExit(f"train.py: non-finite training loss at step {step}")
                gradients = micro_gradients if gradients is None else tree_map(
                    lambda left, right: left + right, gradients, micro_gradients)
            gradients = tree_map(lambda gradient: gradient / tokens, gradients)
            norm = mx.sqrt(sum((mx.sum(g * g) for _, g in tree_flatten(gradients)), mx.array(0.0)))
            gradient_norm = float(norm.item())
            if not math.isfinite(gradient_norm):
                raise SystemExit(f"train.py: non-finite gradient norm at step {step}")
            optimizer.update(model, gradients)
            mx.eval(model.parameters(), optimizer.state)
            consumed += tokens

            held = ""
            if schedule.evaluation_due(step, args.steps):
                held = heldout_loss(model, evaluation)
                evaluations.append({"step": step, "heldout_loss": held})
                print(f"step {step} held-out loss {held:.4f}", flush=True)
            history.writerow([step, consumed, rate, loss_sum / tokens, gradient_norm, held,
                              round(time.perf_counter() - started, 3)])
            stream.flush()

    best = min(evaluations, key=lambda item: item["heldout_loss"])
    result_path.write_text(json.dumps({
        "seed": args.seed,
        "steps": args.steps,
        "parameters": parameter_count,
        "consumed_tokens": consumed,
        "heldout_bytes": heldout_bytes,
        "heldout_target_tokens": heldout_targets,
        "best": best,
        "final": evaluations[-1],
        "evaluations": evaluations,
        "seconds": round(time.perf_counter() - started, 3),
        "mlx_version": mx.__version__,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
