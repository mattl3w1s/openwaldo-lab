# 004: Depth or width at about 10.7M parameters

**Question:** with the parameter count held fixed, is it better to have more layers or wider ones?

| Arm | Layers | Width | MLP width | Heads | Parameters |
|---|---|---|---|---|---|
| baseline (003) | 6 | 384 | 1024 | 6 | 10.72M |
| deep | 12 | 272 | 720 | 4 | 10.68M |
| wide | 3 | 544 | 1448 | 8 | 10.79M |

Head size is 64 in the baseline and 68 in the other two. Everything else is experiment 003's 1,250-step compose, seeds 42, 43 and 44. Differences under about 0.03 are noise (003).

## Result (2026-12-30)

Held-out loss of the selected checkpoint:

| Arm | seed 42 | seed 43 | seed 44 | mean |
|---|---|---|---|---|
| baseline (003, 6 x 384) | 1.490 | 1.516 | 1.515 | 1.507 |
| wide (3 x 544) | 1.543 | 1.532 | 1.526 | 1.534 |
| deep (12 x 272) | 1.580 | 1.568 | 1.608 | 1.586 |

**Deep is worse** than the baseline by 0.079 and than wide by 0.052, on every seed. **Wide against the baseline (0.027 worse) is inside the noise** of about 0.03.

This holds for a fixed 1,250 steps. Both deep and baseline were still improving at the end, so it does not say which shape ends up lower with more training, and it does not compare wall-clock cost.
