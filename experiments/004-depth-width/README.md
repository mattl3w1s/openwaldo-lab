# 004: Depth or width at about 10.7M parameters

**Question:** with the parameter count held fixed, is it better to have more layers or wider ones?

| Arm | Layers | Width | MLP width | Heads | Parameters |
|---|---|---|---|---|---|
| baseline (003) | 6 | 384 | 1024 | 6 | 10.72M |
| deep | 12 | 272 | 720 | 4 | 10.68M |
| wide | 3 | 544 | 1448 | 8 | 10.79M |

Head size is 64 in the baseline and 68 in the other two. Everything else is experiment 003's 1,250-step compose, seeds 42, 43 and 44. Differences under about 0.03 are noise (003).

**Not yet run.**
