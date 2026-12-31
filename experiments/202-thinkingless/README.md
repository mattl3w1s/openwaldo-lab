# 202: Does the Thinkingless edit shorten thinking on a laptop?

**Result, 2026-12-30: unclear by the rule.** The rules below were written before the model was run.

[Thinkingless](https://huggingface.co/Ash-Eriga/Inkling-2-Mini-Thinkingless) is a small untrained edit to five weight matrices of the looped model Inkling-2-Mini. Its card reports fewer thinking tokens at about the same accuracy, from one seed, without the fitting data or code. It ships a control edit of the same size that should do nothing.

**Arms,** all on the same weights ([ggml-org NVFP4 file](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF), llama.cpp b13840): no edit, `thinkingless_lora.gguf`, `thinkingless_control.gguf`.

**Problems:** math word problems that a script of ours generates with known answers. These are **not** the card's benchmarks (GPQA, LiveCodeBench), so a miss here does not refute the card.

**Settings:** reasoning effort medium, the card's sampling (temperature 1.0, top_p 1.0), the same seed for all three arms of a problem.

**Pilot first:** three separate problems per arm, only to check that each arm loads and to measure speed. The number of test problems (30 or more) is then fixed from the speed, before any test problem is run.

**Measures:** for each problem, output tokens of the edit and of the control divided by the unedited model's; answers correct; runs that hit the length limit.

**Rule**

- **Supported:** median edit/base ratio at most 0.85, median control/base ratio between 0.93 and 1.07, and the edit answers at most 2 fewer problems correctly per 30.
- **Not supported:** median edit/base ratio above 0.93.
- **Unclear:** anything else, including a control that also shortens the output.

One seed per problem. This can show a large token effect. It cannot settle accuracy.
Answers are read from the last "Answer: <number>" in the reply; a reply without one counts as wrong. Output is capped at 12,000 tokens.

## Pilot, 2026-12-30, and the number of test problems

Three pilot problems per arm. All arms ran at about **18 output tokens a second** on an M2 Pro. The effort setting appears in the rendered prompt as `Thinking effort level: 0.7`, the server lists the adapter as loaded, and repeating a request with the same seed gives identical output. The pilot's token ratios are not evidence; three problems cannot show anything.

**Test set: 60 problems (20 of each kind), fixed now, before any was run.** At the pilot's speed this is about four hours. The rule's accuracy line becomes: the edit answers at most 4 fewer of the 60 correctly than the unedited model.

## Result, 2026-12-30: unclear

60 test problems, all three arms, medium effort, about 18 output tokens a second. Per-problem numbers are in [results.csv](results.csv).

| Arm | Correct of 60 | Hit 12,000 limit | Median tokens against no edit (95% interval) |
|---|---|---|---|
| No edit | 58 | 1 | |
| Edit | 59 | 0 | **0.88** (0.77 to 0.96) |
| Control | 58 | 1 | 0.99 (0.91 to 1.04) |

The control and accuracy conditions for "supported" are met. The edit's median ratio is not: 0.875, where the rule needed 0.85 or less. It is also below the 0.93 that would have meant "not supported". The interval covers 0.85, so this run cannot place the effect on either side of the line.

### Looked at afterwards (exploratory, not part of the rule)

- **Total output tokens** across the 60 problems: edit 0.70 of no edit (95% 0.59 to 0.85), control 1.00 (0.83 to 1.21).
- **By kind of problem:**

| Kind (20 each) | Median tokens, no edit | Edit: median / total ratio | Control: median / total ratio |
|---|---|---|---|
| trade (short arithmetic) | 347 | 0.96 / 0.96 | 1.01 / 1.01 |
| digits (counting) | 2782 | 0.70 / 0.59 | 0.93 / 0.99 |
| schedule (counting) | 1383 | 0.97 / 0.91 | 0.92 / 1.03 |

The saving is mostly on the long counting problems. One guess is that short problems have little thinking to cut. Nothing here tests that.

The edit and control medians differ by 0.11, but the interval on that difference (-0.22 to 0.01) includes zero.

### Limits

Our own word problems, not GPQA or LiveCodeBench. One seed per problem. Medium effort only. llama.cpp with converted files. Accuracy is near the ceiling in every arm, so this says little about whether the edit costs accuracy. Intervals are bootstrap over problems.

A follow-up that asks about long problems or total tokens needs new problems and a rule written first. These 60 cannot confirm what they suggested.
