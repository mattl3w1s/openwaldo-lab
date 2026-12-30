# 140: Speedrun baseline

**Question:** how many seconds does the 006 trainer take to reach held-out loss 1.53 on this laptop?

**Result (2026-12-30), the number to beat: about 450 seconds.**

| Seed | first evaluation at or below 1.53 | seconds | loss there | loss at step 1,250 | seconds for 1,250 steps |
|---|---|---|---|---|---|
| 42 | step 1,000 | 428 | 1.5296 | 1.5017 | 535 |
| 43 | step 1,050 | 450 | 1.5269 | 1.5179 | 535 |
| 44 | step 1,050 | 450 | 1.5229 | 1.5127 | 535 |

- Held-out loss is measured every 50 steps (about 21 seconds), so the times are no finer than that. Seed 42 crossed by 0.0004.
- Seconds count from the first step and include evaluations. Data loading and model setup are left out.
- 32 GB Apple Silicon laptop on AC power, no other training running, load average about 2 to 3 from the desktop, no thermal warning recorded. MLX 0.33.0.
- The schedule is 006's, 1,250 steps. A shorter schedule is a different run, not a prefix of this one.

## Reproduce

    for seed in 42 43 44; do
        python3 experiments/006-own-trainer/train.py --data runs/006/data --seed $seed --steps 1250 --out runs/140/seed$seed
    done

`runs/006/data` comes from experiment 006. Each `history.csv` has seconds and held-out loss per step.

**Before claiming a speedup:** the held-out text decides when the target is reached, so tune on it and confirm on a second test split that nothing has looked at.
