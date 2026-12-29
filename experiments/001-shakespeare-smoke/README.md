# 001: Tiny Shakespeare smoke run

**Question:** does corpus resolution, training, checkpoint selection and generation work on an M2 Pro (32 GB)?

**Change from upstream rung 0001:** 5.24M byte tokens instead of 81.92M; shorter warmup and intervals. One seed, one run.

**Run:**

    waldo model forecast experiments/001-shakespeare-smoke/compose.yaml
    waldo model train shakespeare-smoke experiments/001-shakespeare-smoke/compose.yaml
    waldo model chat shakespeare-smoke --raw --temperature 0.8 --seed 42 --max-tokens 160 'ROMEO:'

**Result (2026-12-28, waldo c07ed8a, MLX 0.33.0):** 10.7M parameters, 320 steps, 197 s wall time including setup of the run. Held-out loss 5.02 initially, 2.01 at step 320, still falling. About 27.7k tokens/s.

**Samples** have the shape of a play (speaker names, line breaks) but mostly invented words. Upstream reports 1.51 after about 15 times more data.

**Next:** run the full 81.92M tokens (about 50 minutes at this speed, an estimate) and compare loss and samples.
