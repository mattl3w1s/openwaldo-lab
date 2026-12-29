# 133: Grokking on modular addition

**Question:** does a tiny transformer memorize (a + b) mod 97 long before it generalizes, and what does weight decay change?

**Run:** `python train.py --seed 0 --weight-decay 1.0 --train-fraction 0.3 --out log.csv` (420,864 parameters, at most 20,000 steps).

**Result (2026-12-28, three seeds).** First step, checked every 200, at which accuracy passed 99%:

| Train fraction | Weight decay | Train > 99% | Test > 99% |
|---|---|---|---|
| 0.4 | 1.0 | 600 to 800 | 1,400 to 1,600 |
| 0.3 | 1.0 | 200 | 2,000 to 2,400 |
| 0.4 | 0 | 400 | 7,000 to 13,800 |
| 0.3 | 0 | 200 | never (best test 8% to 16%) |

**What it shows:** with 30% of the data and weight decay, the model knows the training pairs by step 200 but needs about ten times longer to work on unseen pairs. Without weight decay it never does, at that data size. More data shrinks the delay and lets it happen without weight decay, much more slowly.

**Not checked:** *how* the model computes the sum (the Fourier structure the source paper looks at). Source: [Spectral edge dynamics](https://arxiv.org/abs/2604.06256).
