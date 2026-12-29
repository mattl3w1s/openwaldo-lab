# 003: Seed noise

**Question:** how much does held-out loss vary between seeds in the short (5.24M token, 320 step) setup?

**Result (2026-12-28):**

| Seed | Held-out loss at step 80 | at step 320 |
|---|---|---|
| 42 (experiment 001) | | 2.01 |
| 43 | 2.87 | 1.98 |
| 44 | 3.35 | 2.44 |

A spread of 0.45. Seed 44 stalled early (3.36 at step 40, 3.35 at step 80) and never caught up.

**What it means:** this setup is too short to compare designs. Most differences we care about are far smaller than 0.45. Before 004 and 005, find a length at which seeds agree, probably by running these three seeds to 1,250 steps.

## Follow-up: 1,250 steps (2026-12-28)

Same setup with `compose-long-seed{42,43,44}.yaml`.

| Seed | Best held-out loss (step) | at step 1250 |
|---|---|---|
| 42 | 1.4898 (1200) | 1.4971 |
| 43 | 1.5160 (1200) | 1.5196 |
| 44 | 1.5149 (1200) | 1.5214 |

The spread is 0.026, down from 0.45 at 320 steps. Seed 44's early stall disappears with more training.

**Use 1,250 steps for comparisons**, with three seeds, and treat differences under about 0.03 as noise. Three seeds give only a rough estimate of that spread.

Seed 43 was interrupted once and resumed; seed 44 ran in one go.
