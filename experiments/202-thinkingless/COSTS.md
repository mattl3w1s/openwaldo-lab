# 202: What a faithful run would cost to rent

Written 2026-12-30. **The speeds are the main unknown:** no batched figure for this model was found. Replace them with a measured number (`python3 costs.py --speed N`) before spending.

At $0.89 an hour, with 1.3x overhead.

| Plan | Million tokens | 70 tok/s | 200 tok/s | 500 tok/s |
|---|---|---|---|---|
| A: GPQA, medium, 3 arms, 1 seed | 3.8 | 20 h, $17 | 7 h, $6 | 3 h, $2 |
| B: both benchmarks, high, 3 arms, 1 seed | 18.6 | 96 h, $85 | 34 h, $30 | 13 h, $12 |
| C: both benchmarks, high and xhigh, 3 arms, 5 seeds | 196.9 | 1016 h, $904 | 356 h, $316 | 142 h, $127 |
| D: both benchmarks, all six efforts, 3 arms, 1 seed | 79.2 | 409 h, $364 | 143 h, $127 | 57 h, $51 |

## At home instead

Measured on the M2 Pro (pilot, one request at a time): about 18 tokens a second. Plan A would take about 57 hours (2.4 days) and plan B about 12 days, at no cost.

## Where the numbers come from

- **Tokens:** the [model card](https://huggingface.co/Ash-Eriga/Inkling-2-Mini-Thinkingless)'s totals. Our runs will differ.
- **Price:** [RunPod's page](https://www.runpod.io/pricing) (marked updated 2026-12-15), secure cloud: RTX 4090 $0.89, L40S $1.09, A100 80 GB $2.09 to $2.19 an hour; volume disk $0.10 per GB-month while running and $0.20 idle. The page lists no community price; third parties quote about $0.34 for a 4090.
- **Speed:** unverified reports of 70 tok/s (llama.cpp) and 76 to 117 tok/s (vLLM) for one request at a time on a 4090. 200 and 500 tok/s stand for batching several requests and are assumptions.
- **Memory:** the 17.6 GB model leaves about 6 GB on a 24 GB card. With 64k-token outputs that may limit how many requests run at once; a larger card costs more an hour but may batch better.
- **Not included:** an idle disk left behind, and the sandbox for running LiveCodeBench code (free on our side).

## Suggestion

Set a cap of $40. Spend the first hour (about $1) measuring batched speed. Run plan B if the measured speed puts it under the cap (about 180 tok/s or more on a 4090); otherwise run plan A. Plan C would answer the single-seed objection but needs a much higher cap or speed.
