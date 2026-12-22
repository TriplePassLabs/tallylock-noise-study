# How much does an AI benchmark score move when nothing changes?

Plan r5, 2026-12-22. r1 was written on 2026-12-21. All five were written before any run of the study was made; the changes are at the end. It is locked with TallyLock 0.3 before the first counted run. Changes after that are listed at the end with a date and a reason.

## Questions

1. Spread. The same model takes the same test 20 times. How far apart are two honest runs?
2. Best of N. How much does picking the best of 2, 3, 5 or 10 runs add to a score?
3. Ranking. When two models are compared on one run each, how often is the order wrong?
4. Gates. With nothing changed, how often does each release rule call a release worse: any drop (TallyLock 0.2, `--rule exact`) and the noise rule (0.3)? With a real change (one model swapped for a weaker one), how often does each catch it?

## Setup

- Models, each at a pinned revision, all open and ungated: Qwen/Qwen3-4B-Instruct-2507, microsoft/Phi-4-mini-instruct, HuggingFaceTB/SmolLM3-3B, Qwen/Qwen3-1.7B, allenai/OLMo-2-0425-1B-Instruct. Thinking modes are off.
- A model stays in the study only if at most 20% of its answers to each test hit the length limit in the last smoke test, which uses the final prompts and no question of the study. Above that, a score measures the limit more than the model.
- Tests: GSM8K, all 1,319 test questions (MIT license); MMLU-Pro, 1,000 questions fixed in advance (MIT license).
- Main arm: temperature 0.7, top_p 0.95, 20 runs per model and test. Greedy arm: temperature 0, 10 runs per model on GSM8K, because many people expect no noise there.
- One prompt per test, the same for every model, zero-shot, in the model's own chat template. The answer may be up to 2,800 tokens long, for both tests and every model. Graded by a program, no judge model.
- Every run is one TallyLock attempt with a result for every question. The runs are recorded with TallyLock 0.3.0b1, the pre-release of 0.3.0; the analysis runs with the released 0.3.0. A question whose request still fails after up to 4 tries is an error, which is not a pass. An answer with no readable result is not an error; it is a normal answer that does not pass. A cut-off answer counts only if it had stated its result before the cut. When more than 1% of the questions of a run have no answer, the run fails. A failed run stays in the ledger and is counted. Nothing is rerun to get a better number.
- All runs of one model are made on one kind of GPU: an NVIDIA L4, or an A100 when no L4 is free for hours. The kind is part of the setup that TallyLock seals, so a run on another kind makes a new plan by design. It is reported for each model.
- A machine that is lost ends nothing. The model goes on from its saved ledger on the same kind of GPU. Every run in the saved ledger counts. A run that is not in it is made under the same number, because nobody saw its result. If that kind of GPU cannot be had again for 48 hours, all 50 runs of the model are made anew on another kind, as new plans. Then only the new set counts, and the unfinished plans are published beside it.

## Analysis, fixed now

- Spread: standard deviation and range of the 20 scores; the mean and 95th percentile of the gap between two runs over all 190 pairs (45 pairs for the 10 runs of the greedy arm).
- Best of N: the exact expected maximum of N runs drawn without replacement from the 20, minus the mean.
- Ranking: for each pair of models, the share of the 400 single-run pairings whose order differs from the order of the 20-run means, ties counted as half. Pairs whose 20-run means are not clearly apart (95% Welch interval holds zero) are reported apart, since they have no known right order.
- Gates: 1,000 seeded draws per model and test of two disjoint groups of 1, 3, 5 and 10 runs from the same 20, through TallyLock's own comparison code, tolerance 0, every other option at its default. Each draw ends in one of five states: worse, unclear, unclear because the runs disagree, too few runs, or not worse. All five are reported. Only "worse" and "too few runs" block a release by default. The noise rule never judges fewer than 3 runs a side, so at 1 run a side its answer is always "too few runs". For a pass rate alone its limit for false "worse" calls is 3.5% (2.5% and 1%, TallyLock spec N-11); the measured share is compared with that. For a real change, the baseline group comes from one model and the candidate group from the next weaker model that is clearly apart.
- Every table is made by one script from the receipt files alone.

## What this will not show

It covers five small models, two tests, one prompt each, one sampling setting and one kind of server. Larger models and agent tasks can be steadier or noisier. Models that reason at length in the open are not covered: the one that was tried left the study by the rule above. It does not rank the models in general, and it does not show that these are their best scores. All models share one sampling setting, which is not the one each maker recommends (SmolLM3's files say temperature 0.6, for example). The 1,000 draws of a model and test all come from the same 20 runs, so they show how the rules act on these runs, not a new experiment each time.

## Changes

r2, 2026-12-22, before any run of the study and before any model answered a question of either test:

- The noise rule of TallyLock 0.3 changed after r1 was written. It now needs at least 3 runs a side, and it can say "too few runs" when a check could not have seen a real loss. Such an answer blocks a release by default, but it is not a claim that something got worse. r1 asked only how often a rule blocks, which would mix the two. The plan now reports each state on its own.
- The rule's own limit for a pass rate is written down, so the result has a number to be held against.
- What happens to a failed request and to a run with many of them is written down. r1 did not say.
- The number of pairs in the greedy arm, and what the 1,000 draws can show, are written down. Nothing else in the questions, the setup or the analysis changed.

r3, 2026-12-22, still before any run of the study and before any model answered a question of either test:

- The noise rule changed again after a review of its code (TallyLock spec r3.3 to r3.5). When a few very bad runs on one side could hide a real drop, it now answers "unclear" with the warning "runs disagree" (N-8b and N-8c). That is a different message from a plain "unclear": it asks for new runs because some of them look broken. The plan now counts it on its own. The questions, the setup and every other part of the analysis are the same.

r4, 2026-12-22, before any run of the study, after two smoke tests on 80 questions that are not in the study (40 from the GSM8K training set, 40 of the MMLU-Pro questions that were not chosen):

- The answer length limit is written down: 2,800 tokens for both tests, as much as fits every question. In the first smoke test the first limits (1,024 for GSM8K and 2,048 for MMLU-Pro) cut off a fifth to a half of the answers of one model.
- The first prompts held an example of the last line, "The answer is 123" or "The answer is (X)", and some models copied it instead of answering. The prompts now describe that line in words. The MMLU-Pro prompt of the second smoke test asked for the letter in parentheses, and one model argued with itself about what that means, so the prompt now asks for the letter only. GRADING.md tells what was seen.
- One grading rule is stricter: the word "a" is not read as option A.
- No question, model, arm or analysis changed. No change was made because of a score.

r5, 2026-12-22, before any run of the study.

Written before the last smoke test:

- The rule that decides which models stay was added to the setup. It was not written blind: the second smoke test had shown that 43 of 80 MMLU-Pro answers of Granite 4.2 hit the length limit, and at most 8 of 80 of any other model (Qwen3-4B). Granite's long answers do not come from a wrong setting: `enable_thinking=False` is the switch that its own template and model card name.
- The last smoke test asks the 40 MMLU-Pro smoke questions again, with the final prompt, two seeds and all six models. The GSM8K prompt and the length limit have not changed since the second smoke test, so the rule takes the GSM8K numbers from there: 17 of 160 for Granite 4.2, and at most 4 of 160 for any other model.
- Written down for the first time: what an unreadable and a cut-off answer count as (GRADING.md said so already), and that all runs of one model use one kind of GPU.
- "What this will not show" now says that the shared sampling setting is not the one each maker recommends (Granite 4.2's card says temperature 1.0).
- The questions and the analysis did not change.

Written while the last smoke test ran and after it:

- The TallyLock versions: 0.3.0b1 records the runs, and its wheel is pinned by hash; the released 0.3.0 runs the analysis.
- What happens when a machine is lost, and that a run on another kind of GPU makes a new plan by design.
- The outcome of the rule, below.

The last smoke test ran on an NVIDIA L4 and gave 80 answers a model to MMLU-Pro:

| Model | Hit the length limit | No readable answer | Passed |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 7 | 7 | 46 |
| Phi-4-mini | 0 | 4 | 41 |
| SmolLM3-3B | 4 | 4 | 36 |
| Granite 4.2 3B | 33 | 28 | 31 |
| Qwen3-1.7B | 1 | 1 | 35 |
| OLMo 2 1B | 1 | 6 | 17 |

Granite 4.2 hit the limit in 33 of 80 answers, more than the 16 that the rule allows, so it left the study with both tests. The other five models stay. That makes 10 pairs of models, 15 plans and 250 runs. "What this will not show" now says that models which reason at length in the open are not covered.
