"""Build the question files from pinned dataset revisions, with no judgment in the choice.

    python build_questions.py            # needs pyarrow and the network
    python build_questions.py --check    # rebuild in memory and compare with data/

The study files hold all 1,319 GSM8K test questions and 1,000 MMLU-Pro test questions. The smoke files hold 40
questions of each kind that are not in the study: GSM8K training questions, and MMLU-Pro test questions that come
next in the same order. Smoke questions are for debugging the code only.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent
SALT = "tallylock-noise-study-v1"
MMLU_COUNT, SMOKE_COUNT = 1000, 40
SOURCES = {
    "gsm8k_test": {"dataset": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
                   "file": "main/test-00000-of-00001.parquet", "license": "MIT"},
    "gsm8k_train": {"dataset": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866",
                    "file": "main/train-00000-of-00001.parquet", "license": "MIT"},
    "mmlu_pro_test": {"dataset": "TIGER-Lab/MMLU-Pro", "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
                      "file": "data/test-00000-of-00001.parquet", "license": "MIT"},
}


def rank(question_id) -> str:
    """The order of the MMLU-Pro and smoke choices: the SHA-256 of a fixed salt and the question ID."""
    return hashlib.sha256(f"{SALT}:{question_id}".encode()).hexdigest()


def quotas(sizes: dict, total: int) -> dict:
    """Seats per category in proportion to its size: whole parts first, then the largest remainders, then the name."""
    everything = sum(sizes.values())
    seats = {name: total * size // everything for name, size in sizes.items()}
    by_remainder = sorted(sizes, key=lambda name: (-(total * sizes[name] % everything), name))
    for name in by_remainder[:total - sum(seats.values())]:
        seats[name] += 1
    return seats


def choose(rows: list, total: int, skip=frozenset()) -> list:
    """The total rows with the lowest rank, category by category, in question ID order. skip holds question texts:
    MMLU-Pro asks some questions twice with different options."""
    sizes = {}
    for row in rows:
        sizes[row["category"]] = sizes.get(row["category"], 0) + 1
    chosen = []
    for name, seats in quotas(sizes, total).items():
        pool = sorted((row for row in rows if row["category"] == name and row["question"].strip() not in skip),
                      key=lambda row: rank(row["question_id"]))
        chosen += pool[:seats]
    return sorted(chosen, key=lambda row: row["question_id"])


def gsm8k_row(case: str, row: dict) -> dict:
    """GSM8K gives its answer after ####, with commas in long numbers."""
    return {"case": case, "question": row["question"], "answer": row["answer"].rsplit("####", 1)[1].strip().replace(",", "")}


def mmlu_row(prefix: str, row: dict) -> dict:
    options = list(row["options"])
    if "ABCDEFGHIJ"[row["answer_index"]] != row["answer"] or row["answer_index"] >= len(options):
        raise ValueError(f"question {row['question_id']}: the answer letter does not match its index")
    return {"case": f"{prefix}-{row['question_id']:05d}", "category": row["category"], "question": row["question"],
            "options": options, "answer": row["answer"]}


def build(tables: dict) -> dict:
    """The four question files from the three source tables."""
    test, train, mmlu = tables["gsm8k_test"], tables["gsm8k_train"], tables["mmlu_pro_test"]
    chosen = choose(mmlu, MMLU_COUNT)
    smoke = choose(mmlu, SMOKE_COUNT, {row["question"].strip() for row in chosen})
    order = sorted(range(len(train)), key=lambda index: rank(f"gsm8k-train-{index}"))[:SMOKE_COUNT]
    return {"gsm8k.jsonl": [gsm8k_row(f"gsm8k-{number:04d}", row) for number, row in enumerate(test, 1)],
            "mmlu_pro_1000.jsonl": [mmlu_row("mmlu-pro", row) for row in chosen],
            "smoke_gsm8k.jsonl": [gsm8k_row(f"smoke-gsm8k-{index + 1:04d}", train[index]) for index in sorted(order)],
            "smoke_mmlu_pro.jsonl": [mmlu_row("smoke-mmlu-pro", row) for row in smoke]}


def encode(rows: list) -> bytes:
    return b"".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n" for row in rows)


def fetch(source: dict) -> bytes:
    url = f"https://huggingface.co/datasets/{source['dataset']}/resolve/{source['revision']}/{source['file']}"
    with urllib.request.urlopen(url, timeout=120) as reply:
        return reply.read()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    import pyarrow.parquet
    record_path = ROOT / "data" / "SOURCES.json"
    record = json.loads(record_path.read_text()) if record_path.is_file() else None
    tables, sources = {}, {}
    for name, source in SOURCES.items():
        data = fetch(source)
        digest = hashlib.sha256(data).hexdigest()
        if record is not None and record["sources"][name]["sha256"] != digest:
            print(f"{name}: the downloaded file is not the recorded one", file=sys.stderr)
            return 1
        tables[name] = pyarrow.parquet.read_table(io.BytesIO(data)).to_pylist()
        sources[name] = {**source, "sha256": digest, "rows": len(tables[name])}
    files = {name: encode(rows) for name, rows in build(tables).items()}
    made = {"salt": SALT, "sources": sources,
            "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "questions": data.count(b"\n")}
                      for name, data in files.items()}}
    if args.check:
        same = made == record and all((ROOT / "data" / name).read_bytes() == data for name, data in files.items())
        print("data/ matches the pinned datasets" if same else "data/ differs from a fresh build")
        return 0 if same else 1
    for name, data in files.items():
        (ROOT / "data" / name).write_bytes(data)
    record_path.write_text(json.dumps(made, indent=2) + "\n")
    print(json.dumps(made["files"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
