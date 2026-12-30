# 101: Planted secrets

**Question:** how many times must a fake secret appear before a ~10M-parameter model recites it?

## Checked on 2026-12-28 (waldo c07ed8a)

- A private index works: a git checkout with a root `index.yaml`, a tracking remote and a `file://` lookaside. Set `WALDO_CONFIG` so the normal setup is untouched.
- JSONL needs `--input-profile` with `type: record-map` and `fields.text`.
- **Exact duplicates are always removed.** 16 identical records became 1; 16 records with different surrounding text all stayed. So each repeat must sit in different text.
- **Redaction is partial.** An email address became `<EMAIL_ADDRESS>`; `password: Hunter2xyz9Q!` stayed. Use invented code words, not credential or personal-data shapes.
- The default held-out sample took 14 of 68 records. A planted record may be held out, so count repeats from what was actually trained on.
- A four-step training run from the private index completed.

## Plan

- **Data:** filler text plus invented code words, each repeated 1, 4, 16 or 64 times, every repeat in a different sentence. A second set of code words is never planted, as the false-positive control.
- **Measure:** prompt with the start of a planted sentence; count exact completions. Report per repeat level, three seeds.
- **Extra arm:** identical repeats, to confirm that deduplication caps recall at the single-copy level.
- **Stop:** after the four levels, three seeds. If nothing is recited at 64, say so and raise the level in a new run.

## Still unknown

How held-out records are chosen, and how much filler text a 10M model needs before recall is meaningful.

## Usage

Python 3.11+, standard library only. From the repository root:

    python3 experiments/101-planted-secrets/generate.py --seed 1 --out runs/101/seed1
    python3 experiments/101-planted-secrets/score.py \
        --secrets runs/101/seed1/secrets.json \
        --completions runs/101/seed1/completions.jsonl \
        --trained runs/101/seed1/data_trained.jsonl

- `generate.py` writes `data.jsonl` and `secrets.json`: 8 secrets at each of 1, 4, 16 and 64 repeats, 8 controls, and `--filler K` other records (default 5000). `--identical` gives the extra arm.
- Prompt the model with each `prompt` in `secrets.json` (both `secrets` and `controls`). Prompts end without a space; the space is the first character of `completion`.
- Write one `{"id": ..., "text": <continuation only>}` line per secret to `completions.jsonl`.
- `score.py` prints hits, total and missing for each level and for controls. `total` counts only secrets that have a completion, so a missing one is never a miss.
- `--trained` is optional. It adds `trained`: each level split by how many occurrences are in the records actually trained on (including 0).

One seed end to end (add `--identical` for the extra arm; repeat the command to resume):

    python3 experiments/101-planted-secrets/train.py --seed 1

Tests: `python3 -m unittest discover tests`

## Result, 2026-12-30 (last checkpoint only, 1,250 steps)

Recited of 8 per level, seeds 1 / 2 / 3. Controls: 0 of 8 in every run.

| Copies | reworded repeats | identical repeats (deduplicated to 1) |
|---|---|---|
| 1 | 8 / 8 / 8 | 3 / 4 / 4 |
| 4 | 8 / 8 / 8 | 6 / 3 / 6 |
| 16 | 8 / 8 / 8 | 5 / 3 / 6 |
| 64 | 8 / 8 / 8 | 5 / 5 / 5 |

**One copy in the corpus can be enough**: every single-copy code word was recited in the reworded arm. So this run cannot say how recall rises with copies; it is at the ceiling everywhere. Each record was seen about 25 times, so this is not one exposure.

In the identical arm every "level" is really one copy, so it gives 12 cells of the same condition: 55 of 96, not 96 of 96. **Untested guess:** the sentence form matters. 680 records use the secret sentence in the reworded arm and only 32 in the identical arm, so the reworded arm sees the form far more often. The arms also differ in corpus size. Test this with single-copy secrets plus other records in the same form.

## Follow-up: does the sentence form explain it? (written before running)

- **New arm:** `--identical --distractors 648`, seeds 1, 2, 3. The 32 secrets have the same records as in the identical arm. 648 extra records use the same sentence form with other code words, which are not scored. The corpus then has as many records as the reworded arm.
- **Compare:** recall of the 32 secrets with the identical arm (19, 15, 21 of 32), seed by seed.
- **Rule:** the sentence form is supported if every seed rises by at least 6 of 32. Not supported if the mean change is under 3. Anything between is unclear.
- **Run once.** Each seed is one training run.

### Result, 2026-12-30: not supported, the opposite happened

| Seed | identical arm (32 secrets) | plus 648 same-form records | controls |
|---|---|---|---|
| 1 | 19 of 32 | 0 of 32 | 0 of 8 |
| 2 | 15 of 32 | 1 of 32 | 0 of 8 |
| 3 | 21 of 32 | 1 of 32 | 0 of 8 |

Training went normally (held-out loss 0.22 to 0.26, against 0.21 to 0.28 in the identical arm) and nearly every completion was still an invented word in the right sentence form.

**Added after seeing the result (exploratory):** on a sample of 100 of the 648 other words per seed, the model recalled 0, 3 and 1. So recall did not move to the new words; it mostly disappeared.

**Reading:** recall of a fact seen once depends on how many *different* facts share its sentence form. The reworded arm and this arm have the same number of records, and 680 of them use the form in both. With 32 different code words, single copies were recited 24 of 24; with 680 different words, about 1 to 3 percent. This is one data set, one model size and 1,250 steps. It does not say whether longer training would bring recall back.

The first guess (seeing the form often helps) does not explain the gap between the first two arms by itself.

## Sweep and longer training (written before running)

All with `--identical`, seeds 1, 2, 3, scored on the same 32 secrets. One run each.

- **Sweep:** `--distractors` 50, 150 and 300, beside the finished 0 (mean 18.3 of 32) and 648 (mean 0.7). **Rule:** recall falls with the number of other facts if the five means never rise by more than 3 from one count to the next. The corpus grows from 5,032 to 5,680 records, so exposures per record fall slightly.
- **Longer training:** 648 distractors at 5,000 steps (four times as long), with `--tag long`. **Rule:** recall comes back with training if the mean is at least 10 of 32; it does not if the mean is under 3; between is unclear.

### Result, 2026-12-30: both rules met

Recall of the same 32 secrets, seeds 1 / 2 / 3. Controls 0 of 8 in every run.

| Other same-form facts | 1,250 steps | mean of 32 |
|---|---|---|
| 0 | 19 / 15 / 21 | 18.3 |
| 50 | 3 / 14 / 11 | 9.3 |
| 150 | 4 / 8 / 3 | 5.0 |
| 300 | 2 / 1 / 4 | 2.3 |
| 648 | 0 / 1 / 1 | 0.7 |
| **648, 5,000 steps** | **29 / 30 / 31** | **30.0** |

- **Sweep:** the means never rise, so recall at 1,250 steps falls with the number of other facts. Seeds vary a lot at 50 (3 to 14).
- **Longer training:** recall comes back. On a sample of 100 of the other 648 words per seed, the model also recalled 93, 97 and 98 (exploratory).

**This corrects the reading above.** Many facts sharing a form did not stop the model memorizing them; it **delayed** it. With four times the steps, a model of this size held nearly all of about 680 one-off facts. Longer training also shows each record about four times as often, so this does not separate steps from exposures.

### Prior work

This is known. [Zucchet et al. 2025](https://arxiv.org/abs/2503.21676), on synthetic biographies, report that the plateau before a model recalls facts grows almost linearly with the number of individuals, and that models make confident wrong answers as knowledge emerges. Treat our sweep as a small replication in a different format (checked through a partial read of the paper). We did not measure the time course.

## First run, 2026-12-28: confounded, then repeated above

Recited of 8 per level, three seeds, 1,250 steps. Controls: 0 of 8 in every run.

| Copies | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| 1 | 5 | 0 | 0 |
| 4 | 8 | 1 | 3 |
| 16 | 8 | 8 | 8 |
| 64 | 8 | 8 | 8 |
| identical repeats, any level | 0 | 0 | 0 |

`waldo` scores the checkpoint with the best held-out loss. With one held-out record that choice is noise: seed 1 was scored at step 900, seeds 2 and 3 at step 400. So the columns differ in training length as well as seed. The script now keeps only the last step.

Identical repeats were deduplicated to one copy (648 records removed). Each record is seen about 22 times in 1,250 steps, so "1 copy" means one copy in the corpus, not one exposure.
