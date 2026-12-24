# How much does an AI benchmark score move when nothing changes?

People pick AI models by their test scores, and teams stop a new version when its score goes down. But a model gives different
answers each time, so a part of every score is luck. This study measures how big that part is. Five small open models took
two well-known tests 20 times each, and nothing was changed between the runs. The tests are GSM8K (school math) and MMLU-Pro
(hard multiple-choice questions).

The study also tries two release checks on these runs. The simple one blocks a new version when its score is lower at all.
The other is the rule of [TallyLock](https://github.com/TriplePassLabs/tallylock), a free tool that records every run of a
test, failed runs too, and asks whether a loss is more than luck.

<!-- report.py writes from here -->
Status: the plan is locked and the runs are under way. No result is known yet. The forms of all sentences that will stand here
are in `report.py`, for every outcome that the plan allows.
<!-- report.py writes to here -->

## What this does not show

- It covers five small models, two tests, one prompt for each test, one sampling setting and one kind of server. Larger models
  and agents with long tasks can be steadier or noisier.
- Models that reason at length in the open are not covered. One was tried, Granite 4.2 3B. It left before the first run, by a
  rule in the plan, because too many of its answers hit the length limit.
- It is not a ranking of the models. All of them got the same prompt and the same sampling setting, and that is not the setting
  each maker recommends.
- All draws for the release checks come from the same 20 runs of a model. They show how the checks act on these runs. They are
  not a promise for your test.
- A swap to another model is a large change. Whether a check finds a small one depends on the number of questions and runs.
- TallyLock and this study come from the same people, Triple::Pass Labs. So the plan was locked before the first run, every run
  is published, and the next part shows how to check all of it without us.

## Check it yourself

Every run is in one of the 15 receipt files in `receipts/`, one for each model, test and temperature. You can open one on the
[check page](https://triplepasslabs.com/tallylock/verify/). It reads the file in your browser and sends it nowhere. Its first line
says whether all runs of the plan are in the file, and since when they have not changed.

To check all of them and to make every table again (Python 3.11 to 3.14, no GPU, about 15 minutes, most of it for `analysis.py`):

```sh
git clone https://github.com/TriplePassLabs/tallylock-noise-study
cd tallylock-noise-study
python -m pip install tallylock==0.3.0
for file in receipts/*.tallylock.json; do tallylock verify "$file"; done
python analysis.py receipts --out check --no-figures --jobs 8
diff results/tables.md check/tables.md && python report.py results README.md --check
```

From TallyLock 0.3.2 on, `tallylock verify FILE --online` also asks two public servers for the Bitcoin blocks that hold the timestamps.
Do that for one or two files, not for all: it makes more than 100 requests for each file, and the servers limit how many one address may make.

The full text of every answer is one file in the release of this repository, `noise-study-raw.tar`. This grades all of them again:

```sh
python regrade.py noise-study-raw.tar receipts
```

What the receipt files show, and what they cannot show:

- Each one names the commit with the plan, the questions, the prompts and the code. Public timestamp services have signed the
  list of runs after each run, so the plan and the runs existed by then and were not changed later.
- Failed runs are in the same list. A plan has a fixed number of runs, so a left-out run would show.
- Each model had a folder of its own with three records in it: GSM8K and MMLU-Pro at temperature 0.7, and GSM8K at 0. So a
  receipt says "of 3 in repo", and the board says "number 2 in the folder that it comes from". No record is left out: all 15
  are in `receipts/`.
- They cannot show that nobody made other runs somewhere else. There were smoke tests on other questions before the plan was
  locked. [PLAN.md](PLAN.md) and [GRADING.md](GRADING.md) say what they were and what was changed because of them.

## How it was done

[PLAN.md](PLAN.md) has the questions, the setup and the analysis. It was written and locked before the first run.
[GRADING.md](GRADING.md) says how answers are graded: by a program, with the same rules for every model.

- Every model got the same request: one user message, no system message, its own chat template, thinking off.
- SmolLM3's template puts today's date in every prompt. The study writes one fixed date into it, so the prompt is the
  same on every day. Nothing else in any template is changed.
- The sampling settings are those of the plan. Defaults from a model's own repository (top_k, for example) are off.
- Each question of a run got its own random seed, made from the run number, the model and the question. So the
  questions of one run do not share their luck.
- The context is 4,096 tokens for every model, the limit of the smallest one. A longer setting would also switch
  Phi-4-mini to other position factors, even for short prompts.
- Up to 128 questions were answered at the same time. That is how such servers are used, and it is one reason why
  even temperature 0 is not always repeatable.
- Four models ran on an NVIDIA L4 and Qwen3-1.7B on an NVIDIA A100. The plan allows an A100 when no L4 is free for hours. Google
  Colab had refused 31 requests for an L4 in the three hours before. `machines.csv` lists every request for a GPU. No model ran on
  both kinds, so this study does not show whether the kind of GPU changes a score.
- The runs were recorded with TallyLock 0.3.0b1, the pre-release of 0.3.0. The released 0.3.0 did the analysis.

The questions: all 1,319 test questions of GSM8K, and 1,000 of the 12,032 test questions of MMLU-Pro. Each category gets seats
in proportion to its size. Inside a category the questions with the lowest SHA-256 of `tallylock-noise-study-v1:QUESTION_ID`
are taken. MMLU-Pro asks some questions twice with different options; six texts appear twice among the 1,000. Check it with
`python build_questions.py --check` (needs pyarrow and the network).

## Run it again

You need a Linux machine with one NVIDIA GPU of 24 GB, and a day of its time. Start from a clean checkout of your own copy:

```sh
python drive.py locks                                                 # the case list of each test; commit both files
python drive.py smoke --work ../work                                  # a short test, no TallyLock
python drive.py run --work ../work --wheel tallylock-0.3.0b1-py3-none-any.whl
```

`study.json` names the TallyLock wheel by its hash, and the driver refuses any other. `run` installs the pinned server
(`requirements-server.txt`), then makes every run that the ledgers do not hold yet:

```sh
tallylock run --lock locks/gsm8k.json --import cases-jsonl-v1:results.jsonl --config study.json --setup SETUP \
  --max-attempts 20 --repeat 4 -- python eval.py --test gsm8k --model qwen3-1.7b --arm main --seed {seed}
```

After each few runs it writes `state.tar`. After a lost machine, start again with `--resume state.tar`: recorded runs
are kept, and only missing ones are made. With `--models` a machine makes the runs of one model only. The study was made
that way, with one ledger for each model.
All runs of one model must be made on one kind of GPU; the driver refuses another one. No score is printed while the
study runs. At the end `receipts/` holds one receipt file for each plan.

## What is here

| File | What it does |
|---|---|
| `receipts/`, `results/` | the 15 receipt files, and every table and figure made from them |
| `study.json` | models, revisions, sampling, limits: the settings of every run |
| `data/`, `build_questions.py` | the questions, and the script that builds them from pinned datasets |
| `prompts/` | one prompt for each test, the same for every model |
| `eval.py`, `grading.py`, `regrade.py` | one run: ask every question once, grade by program; and grade all raw answers again |
| `serve.sh`, `chat_template.py` | the model server (vLLM) for one model |
| `fetch_wheels.py`, `wheels.json`, `requirements-server.txt` | the pinned server packages, downloaded over many connections with hash checks |
| `drive.py`, `colab_main.py` | every run of the study on one GPU machine, with resume |
| `smoke.py` | a short test of all models on 80 questions that are not in the study |
| `analysis.py`, `figures.py`, `tallylock_adapter.py` | every table and figure, from the receipt files alone |
| `report.py` | the answer part of this page, from the tables |
| `locks/` | the list of questions of each test, locked before the first run |
| `machines.csv` | every GPU machine that the study asked for, when, and what the answer was |

## Tests

```sh
python -m pytest tests
```

The tests need no GPU and no network. Those that need TallyLock 0.3, git or matplotlib are skipped without them.

## License

Code: Apache-2.0. Questions: MIT, see `data/LICENSES.txt`. The answers in the release were written by the five models; their
licenses are in `study.json`.
