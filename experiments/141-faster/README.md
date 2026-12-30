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

## Changes 2 to 5: rules, written before running (2026-12-30)

**Second test split.** `--test-bytes 50000` takes about 50,000 bytes out of training, as 50 blocks spread evenly through the training text. Their loss is written to `test.csv`, which is not opened until the final comparison. The time spent computing it is not counted. The training text is slightly smaller than in 140, so the baseline is measured again.

**Corrected 2026-12-30, after the first screening.** The split was first the last 50,000 bytes of the training text. That stretch opens the same play as the held-out text, so every run stalled near 1.72 and none reached 1.53, base included. Those eight runs are discarded and not interpreted. The rules below are unchanged.

**Measure:** seconds to loss 1.53 on the original held-out text (the development split), with `--compile`, evaluated every 50 old-size steps.

**Screening, seed 42 only, one run each:**

| Name | Change |
|---|---|
| base | none |
| muon-1e-3, muon-3e-3, muon-1e-2 | Muon for the hidden weight matrices at this peak rate |
| lr-2e-3, lr-4e-3 | higher AdamW peak rate |
| short-900 | 900 steps with the same cosine shape |
| batch-32 | 4 micro-batches per step, 2,500 steps |

**Confirm:** in each family (Muon, rate, length, batch), take the fastest variant. If it is at least 10% faster than base, run it and base on seeds 43 and 44.

**Accept a change** if, over three seeds, mean time to 1.53 is at least 10% lower than base and mean test loss at the crossing step is no more than 0.01 above base's. Changes are not combined until each has been judged alone. A run that never reaches 1.53 counts as slower.

## Screening result, 2026-12-30 (seed 42, one run each)

| Name | step reaching 1.53 | seconds | loss at end |
|---|---|---|---|
| base | 1,000 | 385 | 1.507 |
| **batch-32** | 1,400 of 2,500 | **271** | 1.525 |
| lr-2e-3 | 1,250 | 472 | 1.526 |
| short-900 | never | | 1.582 |
| lr-4e-3 | never | | 1.674 |
| muon-1e-2 | never | | 1.816 |
| muon-3e-3 | never | | 1.833 |
| muon-1e-3 | never | | 1.900 |

Only **batch-32** passes screening, so only it goes to three seeds. Muon did much worse at all three rates. That is one seed, default momentum and weight decay, and the learning-rate shape tuned for AdamW, so it does not show Muon cannot help here.

## Confirmation of batch-32, 2026-12-30: rejected

| Seeds 42 / 43 / 44 | seconds to 1.53 on the development text | test loss at that step |
|---|---|---|
| base | 385 / 380 / 379 (mean 381) | 1.339 / 1.338 / 1.355 (mean 1.344) |
| batch-32 | 271 / 271 / 272 (mean 271) | 1.369 / 1.383 / 1.381 (mean 1.378) |

29% faster, but test loss is 0.034 worse, over the 0.01 limit. **Rejected by the rule written beforehand.** No change from screening is accepted; the number to beat stays at 381 s.

**Likely reason (not tested):** batch-32 reaches the target after about 11.5M training tokens against base's 16.4M, so it has learned less of the text in general while doing as well on the development play. The test blocks come from inside the training plays and the development text does not, so they measure different things. A future target should be set on text of one kind for both. That is a change for a new rule, not a reason to revisit this result.
