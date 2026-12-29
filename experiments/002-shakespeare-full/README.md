# 002: Full Tiny Shakespeare

**Question:** how close does an M2 Pro get to the upstream result (held-out loss 1.51, 10.7M parameters, 81.92M tokens)?

**Change from upstream rung 0001:** none. One seed.

**Result (2026-12-28, waldo c07ed8a, MLX 0.33.0):** 2382 s wall time (about 40 minutes). Held-out loss 5.57 initially, **1.53 at step 1,250** (selected), then worse: 2.06 at step 5,000, the end. Upstream reports 1.51, also at step 1,250, on two H200 GPUs. One seed each, so the 0.02 gap says nothing yet.

**What it shows:** the model overtrains on this small corpus. Three quarters of the run made it worse on held-out text, and checkpoint selection is what rescued it.

**Sample** (temperature 0.8, seed 42, prompt `ROMEO:`):

    Yet one that I will respect you or yet?

    BRAKENBURY:
    Good my lord.

    CORIOLANUS:
    Now, my lord;
    Thy advantage and your children this mild
