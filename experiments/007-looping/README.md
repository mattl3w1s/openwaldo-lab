# 007: Loop the whole stack, or only the middle?

**Status: ready to run. Written 2026-12-30, before any run.**

**Question:** with the same six blocks, is it better to run the whole stack twice or to loop only two middle blocks?

**Hypothesis** ([Looped models done right](https://arxiv.org/abs/2610.23036), shown at 730M): the middle loop does better.

| Layout | Blocks run | Effective depth |
|---|---|---|
| flat (baseline) | 0-5 once | 6 |
| loop2 | 0-5 twice | 12 |
| sandwich | 0, 1, then 2, 3 four times, then 4, 5 | 12 |

All have the same parameters. The two looped layouts cost about twice the computation per step of the baseline, so this is not a comparison at equal compute. Initialization is scaled by the six real blocks in every layout.

**Runs:** each layout, seeds 42, 43 and 44, 1,250 steps, `--compile`.

**Rules:** compare held-out loss at step 1,250. A difference under 0.03 is noise (003). The hypothesis is supported if sandwich beats loop2 by more than that on the three-seed mean. Also report each against flat, and seconds per run.

    for layout in flat loop2 sandwich; do for seed in 42 43 44; do
        python3 experiments/006-own-trainer/train.py --data runs/006/data --seed $seed --compile \
            --layout $layout --out runs/007/$layout-seed$seed
    done; done
