"""The question files: the choice rule, the recorded hashes and the shape of every row."""
import hashlib
import json
from pathlib import Path

import build_questions as build

DATA = Path(__file__).resolve().parent.parent / "data"


def rows(name):
    return [json.loads(line) for line in (DATA / name).read_bytes().split(b"\n") if line]


def test_quotas_use_largest_remainders_and_fill_every_seat():
    assert build.quotas({"a": 50, "b": 30, "c": 20}, 10) == {"a": 5, "b": 3, "c": 2}
    # 10/3 each: one seat is left and the first name gets it.
    assert build.quotas({"b": 1, "a": 1, "c": 1}, 10) == {"a": 4, "b": 3, "c": 3}
    assert build.quotas({"a": 667, "b": 333}, 10) == {"a": 7, "b": 3}


def test_choose_takes_the_lowest_hashes_and_honours_skip():
    pool = [{"question_id": number, "category": "x", "question": f"q{number}"} for number in range(50)]
    first = build.choose(pool, 5)
    assert [row["question_id"] for row in first] == sorted(sorted(range(50), key=build.rank)[:5])
    second = build.choose(pool, 5, {row["question"] for row in first})
    assert [row["question_id"] for row in second] == sorted(sorted(range(50), key=build.rank)[5:10])


def test_gsm8k_answers_lose_their_commas():
    assert build.gsm8k_row("c", {"question": "q", "answer": "work 1,000\n#### 1,234"})["answer"] == "1234"


def test_files_match_the_recorded_hashes():
    record = json.loads((DATA / "SOURCES.json").read_text())
    assert set(record["files"]) == {"gsm8k.jsonl", "mmlu_pro_1000.jsonl", "smoke_gsm8k.jsonl", "smoke_mmlu_pro.jsonl"}
    for name, item in record["files"].items():
        data = (DATA / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
        assert data.count(b"\n") == item["questions"]


def test_study_files():
    gsm, mmlu = rows("gsm8k.jsonl"), rows("mmlu_pro_1000.jsonl")
    assert len(gsm) == 1319 and gsm[0]["case"] == "gsm8k-0001" and gsm[-1]["case"] == "gsm8k-1319"
    assert all(row["answer"].lstrip("-").isdigit() for row in gsm)
    assert len(mmlu) == 1000 and len({row["case"] for row in mmlu}) == 1000
    for row in mmlu:
        assert 2 <= len(row["options"]) <= 10 and row["answer"] in "ABCDEFGHIJ"[:len(row["options"])]


def test_smoke_questions_are_not_study_questions():
    for study, smoke in (("gsm8k.jsonl", "smoke_gsm8k.jsonl"), ("mmlu_pro_1000.jsonl", "smoke_mmlu_pro.jsonl")):
        assert len(rows(smoke)) == 40
        assert not {row["question"].strip() for row in rows(study)} & {row["question"].strip() for row in rows(smoke)}
        assert all(row["case"].startswith("smoke-") for row in rows(smoke))
