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
