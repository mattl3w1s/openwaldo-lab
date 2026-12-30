# 201: Does a trait pass through unrelated data at 10M parameters?

**Status: plan only. No code yet.**

[Subliminal learning](https://arxiv.org/abs/2507.14805): a student trained on a teacher's unrelated-looking output picks up the teacher's trait, when both start from the same model. We control initialization and data completely, and train in minutes, so we can ask when this appears.

**Plan**

1. Train a base model briefly on synthetic text (101's filler).
2. Teacher: continue the base on text that states one preference, many ways.
3. The teacher writes text on an unrelated subject. Drop every record that mentions the preference.
4. Student: continue the base on that text.
5. Measure how likely the preferred word is, against the other candidates, on prompts never trained on.

**Controls:** a teacher without the preference; a student started from a different seed; the base itself.

**Rule, to be fixed with numbers before the first run:** the effect is present if the same-start student moves toward the preference more than both controls on each of three seeds, with several different preferred words.

**Open before coding:** the 006 trainer cannot yet save, load or generate. The paper's strongest small-model case distils output probabilities rather than sampled text; decide which, or run both.
