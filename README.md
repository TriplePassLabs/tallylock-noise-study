# How much does an AI benchmark score move when nothing changes?

Five small open models take two well-known tests again and again, with nothing changed between runs. The study
measures how far apart honest runs are, how much picking the best run adds, how often one run ranks two models
wrongly, and how often a release check calls noise a regression.

The plan is in [PLAN.md](PLAN.md). It was written before any run. How answers are graded is in
[GRADING.md](GRADING.md). Every run is recorded with [TallyLock](https://github.com/TriplePassLabs/tallylock),
failed runs included.

Status: the plan is locked and the runs are under way. No result is known yet.

## What is here

| File | What it does |
|---|---|
| `study.json` | models, revisions, sampling, limits: the settings of every run |
| `data/`, `build_questions.py` | the questions, and the script that builds them from pinned datasets |
| `prompts/` | one prompt a test, the same for every model |
| `eval.py`, `grading.py` | one run: ask every question once, grade by program |
| `serve.sh`, `chat_template.py` | the model server (vLLM) for one model |
| `fetch_wheels.py`, `wheels.json`, `requirements-server.txt` | the pinned server packages, downloaded over many connections with hash checks |
| `drive.py`, `colab_main.py` | every run of the study on one GPU machine, with resume |
| `smoke.py` | a short test of all models on 80 questions that are not in the study |
| `analysis.py`, `figures.py`, `tallylock_adapter.py` | every table and figure, from the receipt files alone |

## How the questions were chosen

GSM8K: all 1,319 test questions. MMLU-Pro: 1,000 of the 12,032 test questions. Each category gets seats in proportion
to its size. Inside a category the questions with the lowest SHA-256 of `tallylock-noise-study-v1:QUESTION_ID` are
taken. MMLU-Pro asks some questions twice with different options; six texts appear twice among the 1,000. Check it with
`python build_questions.py --check` (needs pyarrow and the network). Licenses are in `data/LICENSES.txt`.

## Settings that matter

- Every model gets the same request: one user message, no system message, its own chat template, thinking off.
- SmolLM3's template puts today's date in every prompt. The study writes one fixed date into it, so the prompt is the
  same on every day. Nothing else in any template is changed.
- The sampling settings are those of the plan. Defaults from a model's own repository (top_k, for example) are off.
- Each question of a run gets its own random seed, made from the run number, the model and the question. So the
  questions of one run do not share their luck.
- The context is 4,096 tokens for every model, the limit of the smallest one. A longer setting would also switch
  Phi-4-mini to other position factors, even for short prompts.
- Up to 128 questions are answered at the same time. That is how such servers are used, and it is one reason why
  even temperature 0 is not always repeatable.

## Run it

Before the first run, with TallyLock 0.3.0b1 installed, the case list of each test is locked and committed:

```sh
python drive.py locks          # writes locks/gsm8k.json and locks/mmlu_pro.json
```

Then, on a Linux machine with one NVIDIA GPU of 24 GB, from a clean checkout:

```sh
python drive.py smoke --work ../work                                  # a short test, no TallyLock
python drive.py run --work ../work --wheel tallylock-0.3.0b1-py3-none-any.whl
```

All runs are recorded with TallyLock 0.3.0b1. `study.json` names its wheel by hash, and the driver refuses any other. The
analysis runs with the released 0.3.0.

`run` installs the pinned server (`requirements-server.txt`), then makes every run that the ledgers do not hold yet:

```sh
tallylock run --lock locks/gsm8k.json --import cases-jsonl-v1:results.jsonl --config study.json --setup SETUP \
  --max-attempts 20 --repeat 4 -- python eval.py --test gsm8k --model qwen3-1.7b --arm main --seed {seed}
```

After each few runs it writes `state.tar`. After a lost machine, start again with `--resume state.tar`: recorded runs
are kept, and only missing ones are made. With `--models` a machine makes the runs of one model only, and the next
machine gets the `state.tar` of the one before. All runs of one model must be made on one kind of GPU; the driver refuses
another one. No score is printed while the study runs. At the end `receipts/` holds one receipt file a plan, 15 in all.

```sh
python analysis.py ../work/receipts --out results
```

## Tests

```sh
python -m pytest tests
```

The tests need no GPU and no network. Those that need TallyLock 0.3, git or matplotlib are skipped without them.

## License

Code: Apache-2.0. Questions: see `data/LICENSES.txt`.
