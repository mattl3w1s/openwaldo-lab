# 141: Making the 006 trainer faster, one change at a time

**Baseline** ([140](../140-speedrun/README.md)): 428, 450, 450 s to held-out loss 1.53; 535 s for 1,250 steps.

## Change 1: compiled gradient computation (`--compile`), 2026-12-30

| Seed | step reaching 1.53 | seconds | seconds for 1,250 steps | loss at step 1,250 |
|---|---|---|---|---|
| 42 | 950 | 363 | 477 | 1.5017 |
| 43 | 1,050 | 401 | 477 | 1.5094 |
| 44 | 1,050 | 401 | 477 | 1.5203 |

**Keep it.** 1,250 steps take 11% less time (477 s against 535 s) with the same computation: on 100 steps the training loss matches the uncompiled run to within 2e-7. Mean time to 1.53 goes from 443 s to 388 s. Seed 42 also crossed one evaluation earlier, which is run-to-run variation, so read the 11% as the speedup.

Same laptop and conditions as 140, one run per seed. **New number to beat: about 390 s.**
