# How much does an AI benchmark score move when nothing changes?

Plan r1, written on 2026-12-21, before any run was made. It is locked with TallyLock 0.3 before the first counted run. Changes after that are listed at the end with a date and a reason.

## Questions

1. Spread. The same model takes the same test 20 times. How far apart are two honest runs?
2. Best of N. How much does picking the best of 2, 3, 5 or 10 runs add to a score?
3. Ranking. When two models are compared on one run each, how often is the order wrong?
4. Gates. With nothing changed, how often does each release rule block: any drop (TallyLock 0.2, `--rule exact`) and the noise rule (0.3)? With a real change (one model swapped for a weaker one), how often does each catch it?

## Setup

- Models, each at a pinned revision, all open and ungated: Qwen/Qwen3-4B-Instruct-2507, microsoft/Phi-4-mini-instruct, HuggingFaceTB/SmolLM3-3B, ibm-granite/granite-4.2-3b, Qwen/Qwen3-1.7B, allenai/OLMo-2-0425-1B-Instruct. Thinking modes are off.
- Tests: GSM8K, all 1,319 test questions (MIT license); MMLU-Pro, 1,000 questions fixed in advance (MIT license).
- Main arm: temperature 0.7, top_p 0.95, 20 runs per model and test. Greedy arm: temperature 0, 10 runs per model on GSM8K, because many people expect no noise there.
- One prompt per test, the same for every model, zero-shot, in the model's own chat template. Fixed answer length limit. Graded by a program, no judge model.
- Every run is one TallyLock attempt with a result for every question. A failed run stays in the ledger and is counted. Nothing is rerun to get a better number.

## Analysis, fixed now

- Spread: standard deviation and range of the 20 scores; the mean and 95th percentile of the gap between two runs over all 190 pairs.
- Best of N: the exact expected maximum of N runs drawn without replacement from the 20, minus the mean.
- Ranking: for each pair of models, the share of the 400 single-run pairings whose order differs from the order of the 20-run means, ties counted as half. Pairs whose 20-run means are not clearly apart (95% Welch interval holds zero) are reported apart, since they have no known right order.
- Gates: 1,000 seeded draws per model and test of two disjoint groups of 1, 3, 5 and 10 runs from the same 20, through TallyLock's own comparison code, tolerance 0. For a real change, the baseline group comes from one model and the candidate group from the next weaker model that is clearly apart.
- Every table is made by one script from the receipt files alone.

## What this will not show

It covers six small models, two tests, one prompt each, one sampling setting and one kind of server. Larger models and agent tasks can be steadier or noisier. It does not rank the models in general, and it does not show that these are their best scores.
