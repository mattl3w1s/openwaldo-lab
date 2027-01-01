# 007: Loop the whole stack, or only the middle?

**Status: done 2027-01-01, hypothesis not supported. Question and rules written 2026-12-30, before any run.**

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

## Result

Held-out loss at step 1,250, lower is better ([numbers](results.json)):

| Layout | seed 42 | seed 43 | seed 44 | mean | seconds per step |
|---|---|---|---|---|---|
| flat | 1.510 | 1.513 | 1.517 | 1.513 | 0.38 |
| loop2 | 1.574 | 1.541 | 1.522 | 1.545 | 0.76 |
| sandwich | 1.509 | 1.546 | 1.517 | 1.524 | 0.76 |

- **Sandwich against loop2:** sandwich is lower by 0.021, under the 0.03 line, so the hypothesis is **not supported**. Seed 43 went the other way.
- **Against flat:** loop2 is worse by 0.032, just over the line. Sandwich is worse by 0.011, which is noise.
- **Cost:** both looped layouts took about twice as long per step as flat.

So at about 10M parameters and this budget, looping bought nothing: the same parameters run once did at least as well in half the time. This says nothing about the 730M result, or about longer training.
