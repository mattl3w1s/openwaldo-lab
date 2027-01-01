# Roadmap

Written 2026-12-28, updated 2026-12-30. Small models on one M2 Pro (32 GB). The aim is to learn, and to check which published effects show up at about 10M parameters. Most papers below were run at 10 to 300 times that size or more, so "no effect here" is not a refutation.

## Rules for every experiment

1. Write the hypothesis, the comparison and the stopping rule before running.
2. Change one thing. Match parameters **and** say what happened to compute (loops cost more per parameter).
3. Three seeds before calling a difference real.
4. Keep a test split that is never used to choose anything, including checkpoints.
5. Compare tokenizers in bits per byte, never in per-token loss.
6. Record failed runs.

## Phase 0: baselines (waldo only)

| # | Question | Est. time |
|---|---|---|
| 001 | Does the pipeline work? **Done** | 3 min |
| 002 | Full Tiny Shakespeare (81.9M tokens). **Done**: 1.53, upstream 1.51 | 40 min |
| 003 | How much does loss vary across three seeds? This is the noise floor for everything later. **Done**: 0.45 spread, so lengthen the setup first | 10 min |
| 004 | Depth or width at about 10.7M parameters? | 20 min |
| 005 | Byte tokenizer or trained byte-BPE, in bits per byte? | 30 min |

Times assume the 5M-token setup except 002, and are estimates.

## Phase 1: our own trainer

`waldo` supports one decoder family and AdamW only, so the rest needs a small MLX trainer that reads `waldo index export` data.

| # | Question |
|---|---|
| 006 | Can it reproduce 003 within the noise floor? Nothing below counts until it does. **Done: yes**, three seeds within 0.008 |

## Current focus (updated 2026-12-29)

The trainer is verified, so the main line is now a **training speedrun** on it. After that the phases below resume.

| # | Question |
|---|---|
| 140 | On an otherwise idle machine, how many seconds does the 006 trainer take to reach held-out loss 1.53? Three seeds. **Done 2026-12-30: about 450 s** ([140](experiments/140-speedrun/README.md)) |
| 141 | Which single change lowers it most? Try one at a time (compiled training step, batch and learning-rate schedule, Muon, smaller model), three seeds each |

The held-out tail is also what decides when the target is reached, so 140 and 141 need a second, untouched test split before any claim.

Done 2026-12-30: 004 (deep is worse at 1,250 steps; wide is within noise of the baseline) and the corrected 101 (one copy can be enough; recall is at the ceiling, follow-ups found that other one-off facts in the same sentence form delay recall, and four times the training brings it back). The public-scale reference for this kind of work is [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt); ours is a laptop-sized version of the same discipline.

## Queue (2026-12-30)

| Order | What | State |
|---|---|---|
| 1 | [007](experiments/007-looping/README.md): loop the whole stack or only the middle | done: looping did not help |
| 2 | Attention Residuals ([paper](https://arxiv.org/abs/2603.15031)): do learned attention-over-depth residuals help at about 10M, including the 12-layer shape that lost in 004? | idea; needs a trainer change and a written rule |
| 3 | 008: one extra loop against one extra layer, using 007's layouts | parked: 007 found no gain from loops to size up |
| 4 | [201](experiments/201-subliminal/README.md): does a trait pass through unrelated data? | plan; needs save, load and generation in the trainer |

Finished 2026-12-30: [141](experiments/141-faster/README.md) (the compiled step was accepted; batch 32 was faster but lost too much test loss, so the time to beat is 381 s) and [202](experiments/202-thinkingless/README.md) (Thinkingless: unclear by the rule; median ratio 0.88 where 0.85 was needed).

## Phase 2: looped (recurrent-depth) models

| # | Question | Source |
|---|---|---|
| 007 | Loop the whole stack, or only a middle block between a prelude and coda? | [Looped models done right](https://arxiv.org/abs/2610.23036): sandwich won at 730M |
| 008 | How much is one extra loop worth against one extra layer? Sweep loops 1, 2, 4 at equal effective depth | [Iso-depth scaling](https://arxiv.org/abs/2604.21106): about 0.46 of a layer's value, fitted on much larger budgets |
| 009 | Does training become unstable without a constrained input injection? | [Parcae](https://arxiv.org/abs/2604.12946): ablations at 100M to 140M |
| 010 | Loop each layer twice, or the whole stack twice? | [Loop the Loopies](https://arxiv.org/abs/2607.16051): layer loops win only late in very long runs, so expect a tie |
| 011 | Do more loops at test time than in training help? | [Huginn](https://arxiv.org/abs/2502.05171) |

Background: [survey of looped transformers](https://arxiv.org/abs/2611.35712), [training recipes](https://arxiv.org/abs/2610.00673).

## Phase 3: optimizers and reasoning

| # | Question | Source |
|---|---|---|
| 012 | Muon or a *tuned* AdamW? Log failed orthogonalization blocks | [Ingredients study](https://arxiv.org/abs/2611.24540): Muon helped at 51.5M, two seeds; [silent Muon failures](https://arxiv.org/abs/2612.08388), seen at 124M and above |
| 013 | Do multi-timescale averages beat nested loops for Sudoku at 5M? Time 500 steps first | [Simpler Tiny Recursive Models](https://arxiv.org/abs/2611.23677): no released code yet |

## Phase 4: let an agent run the loop

Once 006 works, an agent proposes a change, trains, keeps it only if it beats the noise floor, and records the result. Factory can run this.

- The agent cannot edit the evaluation code or see the test split.
- Fixed budget of runs and wall time per round.
- A list of already-failed ideas is in its context, because agents [re-test them](https://arxiv.org/abs/2609.30541).
- A final check on data the loop never saw, because a single held-out window [can be overfit](https://arxiv.org/abs/2612.07372).

## More to explore

These can run alongside the phases above. "Trainer" means it needs step 006 first.

### Data and provenance (where `waldo` is strongest)

| # | Question | Needs | Source |
|---|---|---|---|
| 101 | Plant fake "secrets" in the data. How many repeats before the model reproduces them, and does deduplication stop it? | waldo | our own question |
| 102 | Retrain without one source. Is it really gone, and can the before and after models together still leak it? | waldo, small attack script | [Extraction after exact unlearning](https://arxiv.org/abs/2505.24379) |
| 103 | Does easy-to-hard ordering help, and does learning rate decay waste the late data? | trainer | [Curriculum dynamics](https://arxiv.org/abs/2601.21698): gap closes by 410M; [LR decay](https://arxiv.org/abs/2511.18903): 1.5B |
| 104 | Can a tiny scout model choose the data order for a bigger one? | trainer | [Small models scout order](https://arxiv.org/abs/2608.14936) |

### Bytes and tokens

| # | Question | Needs | Source |
|---|---|---|---|
| 111 | How many bytes per token is best at our compute? | trainer | [Compute-optimal tokenization](https://arxiv.org/abs/2605.01188), code released |
| 112 | Can a model learn its own chunk boundaries? | trainer | [H-Net](https://arxiv.org/abs/2507.07955): shown at 680M and above |

### Other ways to generate

| # | Question | Needs | Source |
|---|---|---|---|
| 121 | Next-token or masked diffusion, at matched parameters and three seeds? | trainer | [Controlled comparison](https://arxiv.org/abs/2603.22075): one seed, unmatched sizes, both of which we can fix |

### Looking inside

| # | Question | Needs | Source |
|---|---|---|---|
| 131 | Do sparse autoencoders beat a random baseline on our model? | exported weights | [Sanity checks](https://arxiv.org/abs/2602.14111) |
| 132 | Do typos light up more features? | exported weights | [Limits of generalization](https://arxiv.org/abs/2606.26396): 25M character model |
| 133 | Watch grokking happen on modular arithmetic | own script, minutes | [Spectral edge dynamics](https://arxiv.org/abs/2604.06256): 290k parameters |

### Suggested first three

101 (no trainer needed, and it uses what `waldo` is for), 133 (cheap and visual), then 131 (also gives us the reading tools for later looped models).

## Reading notes

Paper claims above come from abstracts and partial readings (the ingredients study was read in full), not from reproducing anything. The two agent-loop links come from search summaries only.
