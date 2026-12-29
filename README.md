# openwaldo-lab

Learning and experiments with [OpenWALDO](https://openwaldo.org): a training-data corpus indexed in Git, the `waldo` CLI, and "compose" files that define a training build.

## Setup

    mise trust && mise install
    mise run setup        # builds pinned waldo into bin/, installs MLX into .venv/

Then `waldo status` (inside this directory) should report the MLX backend as ready. The index shows "not ready" until you configure your own checkout; the managed public index is used automatically.

`waldo` keeps models in `~/.waldo` and its download cache in the system temp directory, both outside this repo.

## Ideas worth knowing

- **Compose**: architecture, ordered stages, corpora and training parameters in one file.
- **Forecast first**: `waldo model forecast <compose>` reports size, steps and memory before training.
- **Provenance**: `waldo model bom <name> out.json` records what a model was trained on.
- Corpus license entries are assertions, not legal opinions. Check them before using a model beyond experiments.

Upstream guides: <https://github.com/openwaldo/docs/tree/main/training>

See [ROADMAP.md](ROADMAP.md) for what comes next.

## Experiments

Each folder under `experiments/` holds a compose and a short note: hypothesis, change, result.

| # | Question | Result |
|---|---|---|
| 001 | Does the pipeline train end to end on this Mac? | Yes. 197 s, held-out loss 5.02 to 2.01 |
| 002 | How close do we get to the upstream result? | 1.53 against 1.51, in 40 min; overtrains after step 1,250 |
| 003 | How much do seeds vary in the short setup? | 1.98 to 2.44: too noisy to compare designs |
| 133 | Can we watch a model grok? | Yes: memorizes by step 200, generalizes around step 2,000 |
