# 006: Our own trainer

**Status: run 2026-12-29. Reproduced.**

**Question:** can a small MLX trainer of our own reproduce experiment 003 within its noise floor?

**Hypothesis:** yes. With the same model, data order and optimizer it lands within about 0.03 of waldo.

**Comparison and stopping rule:** seeds 42, 43 and 44, 1,250 steps each, once each. Compare held-out loss at step 1,200 (and 1,250) with 003:

| Seed | waldo, step 1200 | waldo, step 1250 |
|---|---|---|
| 42 | 1.4898 | 1.4971 |
| 43 | 1.5160 | 1.5196 |
| 44 | 1.5149 | 1.5214 |

Reproduced if every seed is within 0.03 of waldo at both steps. Otherwise record the failed runs, check the assumptions below, and do not start later experiments.

## Result

| Seed | ours, step 1200 | difference | ours, step 1250 | difference |
|---|---|---|---|---|
| 42 | 1.4977 | +0.0079 | 1.5041 | +0.0070 |
| 43 | 1.5168 | +0.0008 | 1.5131 | -0.0065 |
| 44 | 1.5156 | +0.0007 | 1.5209 | -0.0005 |

Every seed is within 0.03 of waldo at both steps. One run each, on MLX 0.33.0, with the laptop also running other jobs, so the wall times in `result.json` are not a clean benchmark.

## Files

- `model.py`: the decoder, 10,721,280 parameters. The block stack is `DecoderLM.layers`, run by `DecoderLM.blocks`, ready to re-arrange for looping (not built).
- `data.py`: reads the JSONL export, splits, frames and batches. Standard library only.
- `schedule.py`: settings, learning rate, dropout seeds, evaluation steps. Standard library only.
- `train.py`: the training loop.

Written by us, following waldo's worker and model (Apache-2.0, copies in `reference/`).

## How to run

From the repository root, after setup (see the top-level README):

    waldo index export core/reference/tiny-shakespeare runs/006/data --format jsonl
    for seed in 42 43 44; do
        python3 experiments/006-own-trainer/train.py --data runs/006/data --seed $seed --steps 1250 --out runs/006/seed$seed
    done

`python3` must have MLX (`.venv`). Each run writes `history.csv` (every step) and `result.json`, and prints held-out loss at step 1, every 50 steps and at the last step. `--steps` also sets the length of the cosine schedule, so a short run is not a prefix of a long one.

## Check the assumptions first

Some settings come from waldo's Go code, which we have not seen. A finished waldo run from 003 records them. Before training:

    python3 experiments/006-own-trainer/schedule.py <waldo run>/artifacts/config.json
    grep -A8 '"evaluation_set"' <waldo run>/RUN-BOM.json

The run folders are under `~/.waldo` (the 001 BOM shows the layout: `runs/0001-<stage>-<id>/`). The first command lists any setting that differs from ours. For the second, `records`, `token_targets` and `text_bytes` should equal 1, and the targets and bytes that `train.py` prints on its first line. If the BOM has no `evaluation_set` under that name, the same numbers appear in the run's evaluations as `heldout_target_tokens` and `heldout_utf8_bytes`.

## What matches waldo

- **Model:** byte ids offset by 3 (pad 0, BOS 1, EOS 2), tied embeddings, RMSNorm (eps 1e-5), RoPE (base 10000), SwiGLU, no biases, dropout 0.2 on the two residual branches only.
- **Initialization:** normal 0.02; attention and MLP output projections redrawn at 0.02/sqrt(12). Same construction and draw order after `mx.random.seed(seed)`.
- **Optimizer:** `mlx.optimizers.AdamW` as the worker calls it, decay 0.1 on **every** parameter (norms and embedding too), no gradient clipping.
- **Step:** 8 micro-batches of 8 sequences; gradients of summed loss, added, then divided by the supervised token count. Dropout seed `seed ^ (step * 1000003 + micro)`.
- **Schedule:** `lr * step / 25` for 25 steps, then cosine over the rest.
- **Training windows:** 257 ids advancing by 256 over one continuous stream, no shuffling.
- **Loss:** summed negative log-likelihood (nats) over held-out targets, EOS included and padding excluded, divided by their count, with dropout off.

## Known differences and assumptions

Assumed, because waldo's Go code decides them:

1. **AdamW betas 0.9 and 0.95, epsilon 1e-8.** Not in the compose. Checked against the `artifacts/config.json` of 003's seed 42 run: beta2 was first guessed as 0.999 and is 0.95. The other settings matched.
2. **Cosine floor `minimum_rate_ratio` = 0.1.** Not in the compose. It matches the same config.
3. **Steps = tokens / (64 × 256) = 1,250.** (The compose's header comment says "5.24M" tokens; its `tokens: 20480000` is what gives 1,250.)
4. **Held-out split.** `contiguous-tail-v1` is taken to be the last `ceil(10% of bytes)`, which gives waldo's 111,540 held-out bytes,, at most 262,144, moved forward to a UTF-8 boundary. waldo may instead cut at a line or other boundary.
5. **Training stream.** The remaining head of the record, plus EOS, repeated back to back. `shuffle_buffer_records: 1` with one record leaves the order unchanged. We assume Go neither drops nor cuts the record into pieces before the worker sees it.
6. **Content filters.** The compose filters on `main_content` and excludes repetitive and boilerplate content. We apply none, assuming they keep the whole record.
7. **Export format.** One JSON object per line with a `text` field, in `*.jsonl` files under the output folder. Any `loss_mask` is ignored.

Deliberately different:

8. No checkpoints, resume, checkpoint selection or saved weights. `result.json` reports the lowest and the final held-out loss. The "lowest" is chosen on the held-out text, as waldo's selected checkpoint is, so it is not an untouched test result.
9. No GPU throttle, progress events or BOM.
10. `history.csv` and the schedule are ours; waldo reports progress every 1% of steps.
11. Only the compose's architecture: no untied output, separate key/value heads, QK normalization or generation.
12. The last step is always evaluated, and so is step 1, as in waldo. Step 0 is not.

Not checked: that MLX here is the version waldo used for 003 (002 records 0.33.0; `result.json` records ours), and that a run gives the same losses as waldo. Even with identical seeds, expect small numerical differences.
