# Tables of the noise study

Made by analysis.py from the receipt files. Scores and gaps are in percent and percentage points.

## Runs

| Test | Model | Arm | Questions | Recorded | Completed |
| --- | --- | --- | --- | --- | --- |
| gsm8k | olmo-2-1b | greedy | 1319 | 10 | 10 |
| gsm8k | olmo-2-1b | main | 1319 | 20 | 20 |
| gsm8k | phi-4-mini | greedy | 1319 | 10 | 10 |
| gsm8k | phi-4-mini | main | 1319 | 20 | 20 |
| gsm8k | qwen3-1.7b | greedy | 1319 | 10 | 10 |
| gsm8k | qwen3-1.7b | main | 1319 | 20 | 20 |
| gsm8k | qwen3-4b-2507 | greedy | 1319 | 10 | 10 |
| gsm8k | qwen3-4b-2507 | main | 1319 | 20 | 20 |
| gsm8k | smollm3-3b | greedy | 1319 | 10 | 10 |
| gsm8k | smollm3-3b | main | 1319 | 20 | 20 |
| mmlu_pro | olmo-2-1b | main | 1000 | 20 | 20 |
| mmlu_pro | phi-4-mini | main | 1000 | 20 | 20 |
| mmlu_pro | qwen3-1.7b | main | 1000 | 20 | 20 |
| mmlu_pro | qwen3-4b-2507 | main | 1000 | 20 | 20 |
| mmlu_pro | smollm3-3b | main | 1000 | 20 | 20 |

| Model | Server |
| --- | --- |
| olmo-2-1b | Server: vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, on one NVIDIA L4. Number format bfloat16, context 4,096 tokens, at most 128 questions at the same time. Each question is one user message in the model's own chat template, without a system message. The plan of the study is PLAN.md. |
| phi-4-mini | Server: vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, on one NVIDIA L4. Number format bfloat16, context 4,096 tokens, at most 128 questions at the same time. Each question is one user message in the model's own chat template, without a system message. The plan of the study is PLAN.md. |
| qwen3-1.7b | Server: vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, on one NVIDIA A100-SXM4-40GB. Number format bfloat16, context 4,096 tokens, at most 128 questions at the same time. Each question is one user message in the model's own chat template, without a system message. The plan of the study is PLAN.md. |
| qwen3-4b-2507 | Server: vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, on one NVIDIA L4. Number format bfloat16, context 4,096 tokens, at most 128 questions at the same time. Each question is one user message in the model's own chat template, without a system message. The plan of the study is PLAN.md. |
| smollm3-3b | Server: vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, on one NVIDIA L4. Number format bfloat16, context 4,096 tokens, at most 128 questions at the same time. Each question is one user message in the model's own chat template, without a system message. The plan of the study is PLAN.md. |

## 1. Spread

Gap: the difference of two runs, over all pairs.

| Test | Model | Arm | Runs | Mean | SD | Lowest | Highest | Range | Mean gap | 95% of gaps at most |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k | olmo-2-1b | greedy | 10 | 68.63 | 0.29 | 68.16 | 69.07 | 0.91 | 0.34 | 0.68 |
| gsm8k | olmo-2-1b | main | 20 | 68.12 | 0.91 | 66.64 | 69.60 | 2.96 | 1.06 | 2.43 |
| gsm8k | phi-4-mini | greedy | 10 | 90.65 | 0.43 | 89.84 | 91.28 | 1.44 | 0.51 | 1.14 |
| gsm8k | phi-4-mini | main | 20 | 90.06 | 0.59 | 89.08 | 90.90 | 1.82 | 0.69 | 1.52 |
| gsm8k | qwen3-1.7b | greedy | 10 | 80.84 | 0.46 | 79.91 | 81.43 | 1.52 | 0.52 | 1.21 |
| gsm8k | qwen3-1.7b | main | 20 | 80.87 | 0.69 | 79.45 | 82.26 | 2.81 | 0.78 | 1.90 |
| gsm8k | qwen3-4b-2507 | greedy | 10 | 93.75 | 0.21 | 93.40 | 94.01 | 0.61 | 0.25 | 0.53 |
| gsm8k | qwen3-4b-2507 | main | 20 | 93.97 | 0.34 | 93.40 | 94.69 | 1.29 | 0.40 | 0.91 |
| gsm8k | smollm3-3b | greedy | 10 | 85.97 | 0.36 | 85.52 | 86.66 | 1.14 | 0.43 | 0.99 |
| gsm8k | smollm3-3b | main | 20 | 84.72 | 0.67 | 83.32 | 86.05 | 2.73 | 0.77 | 1.82 |
| mmlu_pro | olmo-2-1b | main | 20 | 16.31 | 1.35 | 14.20 | 18.60 | 4.40 | 1.59 | 3.50 |
| mmlu_pro | phi-4-mini | main | 20 | 54.66 | 0.74 | 53.20 | 56.00 | 2.80 | 0.85 | 1.90 |
| mmlu_pro | qwen3-1.7b | main | 20 | 51.12 | 0.70 | 50.20 | 52.70 | 2.50 | 0.81 | 1.80 |
| mmlu_pro | qwen3-4b-2507 | main | 20 | 65.36 | 0.88 | 63.60 | 66.80 | 3.20 | 1.00 | 2.50 |
| mmlu_pro | smollm3-3b | main | 20 | 47.44 | 1.21 | 45.00 | 49.30 | 4.30 | 1.41 | 3.30 |

## 2. Best of N

Points that the best of N runs adds to the mean.

| Test | Model | Arm | N = 2 | N = 3 | N = 5 | N = 10 |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k | olmo-2-1b | greedy | 0.17 | 0.26 | 0.36 | 0.44 |
| gsm8k | olmo-2-1b | main | 0.53 | 0.81 | 1.10 | 1.38 |
| gsm8k | phi-4-mini | greedy | 0.25 | 0.37 | 0.49 | 0.63 |
| gsm8k | phi-4-mini | main | 0.35 | 0.51 | 0.65 | 0.78 |
| gsm8k | qwen3-1.7b | greedy | 0.26 | 0.36 | 0.45 | 0.58 |
| gsm8k | qwen3-1.7b | main | 0.39 | 0.58 | 0.81 | 1.14 |
| gsm8k | qwen3-4b-2507 | greedy | 0.12 | 0.18 | 0.23 | 0.26 |
| gsm8k | qwen3-4b-2507 | main | 0.20 | 0.31 | 0.43 | 0.59 |
| gsm8k | smollm3-3b | greedy | 0.21 | 0.34 | 0.50 | 0.69 |
| gsm8k | smollm3-3b | main | 0.39 | 0.58 | 0.80 | 1.08 |
| mmlu_pro | olmo-2-1b | main | 0.79 | 1.19 | 1.58 | 1.95 |
| mmlu_pro | phi-4-mini | main | 0.42 | 0.62 | 0.83 | 1.11 |
| mmlu_pro | qwen3-1.7b | main | 0.40 | 0.64 | 0.91 | 1.23 |
| mmlu_pro | qwen3-4b-2507 | main | 0.50 | 0.73 | 0.98 | 1.24 |
| mmlu_pro | smollm3-3b | main | 0.71 | 1.04 | 1.37 | 1.71 |

## 3. Ranking: pairs that are clearly apart

| Test | Higher mean | Lower mean | Gap of means | Single runs in the other order, % |
| --- | --- | --- | --- | --- |
| gsm8k | qwen3-4b-2507 | phi-4-mini | 3.91 | 0.0 |
| gsm8k | qwen3-4b-2507 | smollm3-3b | 9.24 | 0.0 |
| gsm8k | qwen3-4b-2507 | qwen3-1.7b | 13.09 | 0.0 |
| gsm8k | qwen3-4b-2507 | olmo-2-1b | 25.85 | 0.0 |
| gsm8k | phi-4-mini | smollm3-3b | 5.33 | 0.0 |
| gsm8k | phi-4-mini | qwen3-1.7b | 9.18 | 0.0 |
| gsm8k | phi-4-mini | olmo-2-1b | 21.94 | 0.0 |
| gsm8k | smollm3-3b | qwen3-1.7b | 3.85 | 0.0 |
| gsm8k | smollm3-3b | olmo-2-1b | 16.60 | 0.0 |
| gsm8k | qwen3-1.7b | olmo-2-1b | 12.75 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | phi-4-mini | 10.71 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | qwen3-1.7b | 14.24 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | smollm3-3b | 17.93 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | olmo-2-1b | 49.05 | 0.0 |
| mmlu_pro | phi-4-mini | qwen3-1.7b | 3.54 | 0.0 |
| mmlu_pro | phi-4-mini | smollm3-3b | 7.22 | 0.0 |
| mmlu_pro | phi-4-mini | olmo-2-1b | 38.35 | 0.0 |
| mmlu_pro | qwen3-1.7b | smollm3-3b | 3.69 | 0.0 |
| mmlu_pro | qwen3-1.7b | olmo-2-1b | 34.81 | 0.0 |
| mmlu_pro | smollm3-3b | olmo-2-1b | 31.13 | 0.0 |

## 3. Ranking: pairs that are not clearly apart, so the right order is not known

None.

## 4. Gates: nothing changed

Share of draws in percent. Says worse: the release is blocked. Too few runs: the rule will not judge, which
also blocks unless the team allows it. Unclear and runs disagree: a warning, not a block. The exact rule knows only
worse and not worse.

| Test | Baseline | Runs a side | exact: says worse | exact: unclear | exact: runs disagree | exact: too few runs | noise: says worse | noise: unclear | noise: runs disagree | noise: too few runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k | olmo-2-1b | 1 | 47.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | olmo-2-1b | 3 | 59.6 | 0.0 | 0.0 | 0.0 | 3.7 | 41.7 | 2.7 | 0.0 |
| gsm8k | olmo-2-1b | 5 | 64.6 | 0.0 | 0.0 | 0.0 | 2.4 | 46.0 | 2.3 | 0.0 |
| gsm8k | olmo-2-1b | 10 | 65.8 | 0.0 | 0.0 | 0.0 | 2.8 | 44.3 | 2.4 | 0.0 |
| gsm8k | phi-4-mini | 1 | 47.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | phi-4-mini | 3 | 56.0 | 0.0 | 0.0 | 0.0 | 2.3 | 43.5 | 1.7 | 0.0 |
| gsm8k | phi-4-mini | 5 | 60.1 | 0.0 | 0.0 | 0.0 | 2.7 | 46.2 | 1.5 | 0.0 |
| gsm8k | phi-4-mini | 10 | 53.9 | 0.0 | 0.0 | 0.0 | 3.5 | 43.8 | 2.1 | 0.0 |
| gsm8k | qwen3-1.7b | 1 | 47.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | qwen3-1.7b | 3 | 57.5 | 0.0 | 0.0 | 0.0 | 1.0 | 44.5 | 2.1 | 0.0 |
| gsm8k | qwen3-1.7b | 5 | 62.9 | 0.0 | 0.0 | 0.0 | 2.0 | 47.2 | 0.7 | 0.0 |
| gsm8k | qwen3-1.7b | 10 | 64.6 | 0.0 | 0.0 | 0.0 | 1.3 | 47.5 | 0.0 | 0.0 |
| gsm8k | qwen3-4b-2507 | 1 | 47.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | qwen3-4b-2507 | 3 | 56.9 | 0.0 | 0.0 | 0.0 | 1.4 | 43.6 | 1.5 | 0.0 |
| gsm8k | qwen3-4b-2507 | 5 | 59.0 | 0.0 | 0.0 | 0.0 | 1.8 | 45.8 | 0.6 | 0.0 |
| gsm8k | qwen3-4b-2507 | 10 | 66.1 | 0.0 | 0.0 | 0.0 | 2.4 | 43.7 | 0.7 | 0.0 |
| gsm8k | smollm3-3b | 1 | 48.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | smollm3-3b | 3 | 56.0 | 0.0 | 0.0 | 0.0 | 1.7 | 45.7 | 0.7 | 0.0 |
| gsm8k | smollm3-3b | 5 | 58.5 | 0.0 | 0.0 | 0.0 | 2.8 | 45.1 | 0.1 | 0.0 |
| gsm8k | smollm3-3b | 10 | 65.6 | 0.0 | 0.0 | 0.0 | 2.9 | 49.2 | 0.0 | 0.0 |
| mmlu_pro | olmo-2-1b | 1 | 49.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | olmo-2-1b | 3 | 58.2 | 0.0 | 0.0 | 0.0 | 2.9 | 39.3 | 4.6 | 0.0 |
| mmlu_pro | olmo-2-1b | 5 | 63.3 | 0.0 | 0.0 | 0.0 | 3.0 | 41.0 | 5.2 | 0.0 |
| mmlu_pro | olmo-2-1b | 10 | 69.4 | 0.0 | 0.0 | 0.0 | 2.4 | 45.7 | 3.4 | 0.0 |
| mmlu_pro | phi-4-mini | 1 | 47.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | phi-4-mini | 3 | 56.3 | 0.0 | 0.0 | 0.0 | 0.7 | 47.3 | 0.0 | 0.0 |
| mmlu_pro | phi-4-mini | 5 | 62.1 | 0.0 | 0.0 | 0.0 | 0.0 | 50.7 | 0.0 | 0.0 |
| mmlu_pro | phi-4-mini | 10 | 65.9 | 0.0 | 0.0 | 0.0 | 0.1 | 48.7 | 0.0 | 0.0 |
| mmlu_pro | qwen3-1.7b | 1 | 46.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | qwen3-1.7b | 3 | 61.7 | 0.0 | 0.0 | 0.0 | 0.7 | 47.2 | 0.0 | 0.0 |
| mmlu_pro | qwen3-1.7b | 5 | 64.0 | 0.0 | 0.0 | 0.0 | 0.1 | 49.5 | 0.0 | 0.0 |
| mmlu_pro | qwen3-1.7b | 10 | 66.4 | 0.0 | 0.0 | 0.0 | 0.1 | 46.4 | 0.0 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | 1 | 47.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | qwen3-4b-2507 | 3 | 58.6 | 0.0 | 0.0 | 0.0 | 1.5 | 45.1 | 4.2 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | 5 | 60.0 | 0.0 | 0.0 | 0.0 | 2.8 | 42.9 | 2.8 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | 10 | 64.6 | 0.0 | 0.0 | 0.0 | 2.0 | 43.2 | 4.2 | 0.0 |
| mmlu_pro | smollm3-3b | 1 | 49.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | smollm3-3b | 3 | 59.8 | 0.0 | 0.0 | 0.0 | 2.1 | 47.4 | 2.6 | 0.0 |
| mmlu_pro | smollm3-3b | 5 | 62.6 | 0.0 | 0.0 | 0.0 | 2.5 | 47.0 | 2.7 | 0.0 |
| mmlu_pro | smollm3-3b | 10 | 62.6 | 0.0 | 0.0 | 0.0 | 2.3 | 43.0 | 2.0 | 0.0 |
| all | mean | 1 | 47.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| all | mean | 3 | 58.1 | 0.0 | 0.0 | 0.0 | 1.8 | 44.5 | 2.0 | 0.0 |
| all | mean | 5 | 61.7 | 0.0 | 0.0 | 0.0 | 2.0 | 46.1 | 1.6 | 0.0 |
| all | mean | 10 | 64.5 | 0.0 | 0.0 | 0.0 | 2.0 | 45.6 | 1.5 | 0.0 |

## 4. Gates: the next weaker model

Share of draws in percent. Says worse: the release is blocked. Too few runs: the rule will not judge, which
also blocks unless the team allows it. Unclear and runs disagree: a warning, not a block. The exact rule knows only
worse and not worse.

| Test | Baseline | Candidate | Runs a side | exact: says worse | exact: unclear | exact: runs disagree | exact: too few runs | noise: says worse | noise: unclear | noise: runs disagree | noise: too few runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k | phi-4-mini | smollm3-3b | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | phi-4-mini | smollm3-3b | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | phi-4-mini | smollm3-3b | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | phi-4-mini | smollm3-3b | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | qwen3-1.7b | olmo-2-1b | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | qwen3-1.7b | olmo-2-1b | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | qwen3-1.7b | olmo-2-1b | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | qwen3-1.7b | olmo-2-1b | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | qwen3-4b-2507 | phi-4-mini | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | qwen3-4b-2507 | phi-4-mini | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | qwen3-4b-2507 | phi-4-mini | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | qwen3-4b-2507 | phi-4-mini | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | smollm3-3b | qwen3-1.7b | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| gsm8k | smollm3-3b | qwen3-1.7b | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | smollm3-3b | qwen3-1.7b | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| gsm8k | smollm3-3b | qwen3-1.7b | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | phi-4-mini | qwen3-1.7b | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | phi-4-mini | qwen3-1.7b | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | phi-4-mini | qwen3-1.7b | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | phi-4-mini | qwen3-1.7b | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | qwen3-1.7b | smollm3-3b | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | qwen3-1.7b | smollm3-3b | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | qwen3-1.7b | smollm3-3b | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | qwen3-1.7b | smollm3-3b | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | phi-4-mini | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | qwen3-4b-2507 | phi-4-mini | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | phi-4-mini | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | qwen3-4b-2507 | phi-4-mini | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | smollm3-3b | olmo-2-1b | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| mmlu_pro | smollm3-3b | olmo-2-1b | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | smollm3-3b | olmo-2-1b | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| mmlu_pro | smollm3-3b | olmo-2-1b | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| all | mean |  | 1 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| all | mean |  | 3 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| all | mean |  | 5 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| all | mean |  | 10 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
