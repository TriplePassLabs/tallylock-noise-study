"""eval.py against a fake server: request shape, grading, retries, failed runs and repeatable files."""
import gzip
import json

import pytest

import eval as study_eval
from fake_server import completion, serve

CONFIG = json.loads((study_eval.ROOT / "study.json").read_text())
SMOKE = study_eval.read_rows(study_eval.ROOT / "data/smoke_gsm8k.jsonl")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(study_eval.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(study_eval.ask, "__defaults__", (lambda seconds: None,))


def run(tmp_path, url, *extra, seed=3, test="gsm8k", arm="main"):
    code = study_eval.main(["--test", test, "--model", "qwen3-1.7b", "--arm", arm, "--seed", str(seed), "--smoke",
                            "--server", url, "--results", str(tmp_path / "results.jsonl"), "--raw", str(tmp_path / "raw"), *extra])
    results = tmp_path / "results.jsonl"
    return code, study_eval.read_rows(results) if results.exists() else None


def gold(body):
    return next(row["answer"] for row in SMOKE if row["question"].strip() in body["messages"][0]["content"])


def test_a_run_writes_one_graded_row_a_question(tmp_path, capsys):
    with serve(lambda body, attempt: (200, completion(f"The answer is {gold(body)}"))) as (url, log):
        code, rows = run(tmp_path, url)
    assert code == 0 and [row["case"] for row in rows] == [row["case"] for row in SMOKE]
    assert all(row["pass"] is True for row in rows)
    assert rows[0]["metadata"]["extracted"] == SMOKE[0]["answer"] and rows[0]["run"] == "smoke.gsm8k.qwen3-1.7b.main.3"
    path, body = log[0]
    assert path == "/v1/chat/completions" and body["temperature"] == 0.7 and body["top_p"] == 0.95
    assert body["max_tokens"] == 2800 and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert len({body["seed"] for _, body in log}) == len(SMOKE)
    raw = gzip.decompress((tmp_path / "raw/smoke.gsm8k.qwen3-1.7b.main.3.jsonl.gz").read_bytes())
    assert json.loads(raw.split(b"\n")[0])["text"] == f"The answer is {SMOKE[0]['answer']}"
    shown = capsys.readouterr()
    assert "40 of 40 answered, 0 cut off, 280 tokens" in shown.out and "pass" not in shown.out + shown.err


def test_same_answers_give_the_same_files_and_the_seed_tells_runs_apart(tmp_path):
    with serve(lambda body, attempt: (200, completion("The answer is 1"))) as (url, _):
        files = []
        for folder, seed in (("a", 1), ("b", 1), ("c", 2)):
            run(tmp_path / folder, url, seed=seed)
            files.append((tmp_path / folder / "results.jsonl").read_bytes())
            files.append(next((tmp_path / folder / "raw").iterdir()).read_bytes())
    assert files[0] == files[2] and files[1] == files[3] and files[0] != files[4]


def test_a_failed_request_is_tried_again_and_then_becomes_an_error_row(tmp_path):
    first = SMOKE[0]["question"].strip()

    def answer(body, attempt):
        text = body["messages"][0]["content"]
        if first in text:
            return 503, b"busy"
        return (200, completion("The answer is 1")) if attempt == 3 else (200, b"not json")

    config = {**CONFIG, "request": {**CONFIG["request"], "max_unanswered_percent": 5}}
    with serve(answer) as (url, log), pytest.MonkeyPatch.context() as patch:
        patch.setattr(study_eval, "load_config", lambda: config)
        code, rows = run(tmp_path, url)
    assert code == 0 and rows[0] == {"case": SMOKE[0]["case"], "error": "HTTP 503 after 4 tries",
                                        "run": "smoke.gsm8k.qwen3-1.7b.main.3"}
    assert all("pass" in row for row in rows[1:])
    assert sum(first in body["messages"][0]["content"] for _, body in log) == 4


def test_a_request_the_server_refuses_is_not_repeated(tmp_path):
    with serve(lambda body, attempt: (400, b"too long")) as (url, log):
        code, rows = run(tmp_path, url)
    assert code == 1 and rows is None
    asked = [body["seed"] for _, body in log]
    assert 1 <= len(asked) == len(set(asked)) <= len(SMOKE)


def test_a_dead_server_fails_the_run_and_leaves_no_old_results(tmp_path, monkeypatch):
    monkeypatch.setattr(study_eval, "load_config", lambda: {**CONFIG, "request": {**CONFIG["request"], "server_wait_seconds": 0}})
    (tmp_path / "results.jsonl").write_text("old\n")
    code, rows = run(tmp_path, "http://127.0.0.1:1/v1")
    assert code == 1 and rows is None


def test_a_cut_off_answer_is_not_passed_by_its_last_number(tmp_path):
    with serve(lambda body, attempt: (200, completion(f"so far {gold(body)}", finish="length"))) as (url, _):
        code, rows = run(tmp_path, url)
    assert code == 0 and not any(row["pass"] for row in rows)
    assert {row["metadata"]["finish"] for row in rows} == {"length"} and rows[0]["metadata"]["extracted"] is None


def test_mmlu_prompt_lists_the_options_and_leaves_braces_alone():
    row = {"question": "What is \\frac{a}{b} in {options}?", "options": ["one", "two"]}
    text = study_eval.prompt_text((study_eval.ROOT / "prompts/mmlu_pro.txt").read_text(), row)
    assert text.startswith("What is \\frac{a}{b} in {options}?\n\n(A) one\n(B) two\n\nThink step by step.")
    assert text.endswith("followed by the letter of the correct option in parentheses.")
    assert "(X)" not in text.replace(row["question"], "")


def test_every_study_question_makes_a_request():
    for test, item in CONFIG["tests"].items():
        template = (study_eval.ROOT / item["prompt"]).read_text()
        rows = study_eval.read_rows(study_eval.ROOT / item["file"])
        bodies = [study_eval.request_body(CONFIG, test, "qwen3-1.7b", "main", 1, template, row) for row in rows]
        assert len({body["seed"] for body in bodies}) == len(rows)
        assert all("{question}" not in body["messages"][0]["content"] for body in bodies)


def test_the_greedy_arm_has_no_mmlu_pro(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, "http://127.0.0.1:1/v1", test="mmlu_pro", arm="greedy")


def test_a_run_that_has_failed_stops_asking(tmp_path, monkeypatch):
    monkeypatch.setattr(study_eval, "load_config", lambda: {**CONFIG, "request": {**CONFIG["request"], "in_flight": 1}})
    with serve(lambda body, attempt: (400, b"no")) as (url, log):
        code, rows = run(tmp_path, url)
    assert code == 1 and rows is None and len(log) == 1      # 1 of 40 is more than 1%
