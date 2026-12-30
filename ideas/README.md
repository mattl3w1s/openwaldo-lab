# Ideas

Things worth testing, from our reading. An idea moves to [ROADMAP.md](../ROADMAP.md) once it has a question and a rule. Summaries are ours; the sources' claims and the citations in our notes have not been checked unless stated.

| Idea | What we would test | Fit for this lab | Status |
|---|---|---|---|
| Agent swarms ([Spool](https://github.com/matt-quant-heads-io/spool), [launch post](https://x.com/stevemoraco/status/2138237034376618337)) | With the same model and token budget, does agent discussion beat independent answers and a vote? The launch reports volume and cost, not accuracy. | Low to medium: about coordination, not how models learn. Published comparisons exist, so expect a replication. Its documented setup is Linux. | idea |
| Bigger tasks for coding agents ([Addy Osmani](https://x.com/addyosmani/status/2136723307953262903)) | Does a way to check its own work raise the size of task an agent finishes? | Engineering practice; belongs in [Factory](https://github.com/mattl3w1s/factory) | idea |
| Verification loops ([Ben Holmes](https://x.com/bholmesdev/status/2138010573598032078)) | Do checks and review notice planted bugs? | Factory | planned there: `docs/research/2026-12-30-mutation-testing-plan.md` |
| Thinkingless: a rank-1 weight edit to a looped model ([model card](https://huggingface.co/Ash-Eriga/Inkling-2-Mini-Thinkingless)) | Does it cut thinking tokens on our own hardware, with the author's norm-matched control beside it? The card reports one seed and gives no fitting data or code. | **High**: continues our weight-edit work and fits 007. A 10 to 18 GB download. | idea |
| OpenNeon ([repository](https://github.com/kyegomez/Open-Neon)): Attention Residuals ([paper](https://arxiv.org/abs/2603.15031)) | Do learned attention-over-depth residuals help at about 10M, especially in the 12-layer shape that lost in 004? | **High**: a small change to our trainer, compared against known baselines. | idea |
