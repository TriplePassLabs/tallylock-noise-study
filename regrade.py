"""Grade every raw answer of the study again and compare each grade with the receipt files.

    python regrade.py RAW RECEIPTS

RAW is the folder with the raw answers (TEST.MODEL.ARM.RUN.jsonl.gz), or a tar file that holds them. Needs TallyLock, which
checks the receipt files first. Exit 1 when a file is missing or a grade differs.
"""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import eval as study_eval
import grading
import tallylock_adapter as adapter


def raw_files(source: Path):
    """The name and the unpacked bytes of every raw file."""
    if source.is_dir():
        for path in sorted(source.glob("*.jsonl.gz")):
            yield path.name, gzip.decompress(path.read_bytes())
        return
    with tarfile.open(source) as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".jsonl.gz"):
                yield Path(member.name).name, gzip.decompress(archive.extractfile(member).read())


def grades(data: bytes, kind: str, answers: dict) -> dict:
    """The grade of every question of one run: 1 for passed, 0 for everything else."""
    rows = [json.loads(line) for line in data.split(b"\n") if line]
    return {row["case"]: int("error" not in row and grading.grade(kind, row["text"], answers[row["case"]], row["finish"] == "length")[0]) for row in rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw", type=Path)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args(argv)
    config, want = study_eval.load_config(), {}
    for path in sorted(args.receipts.glob("*.tallylock.json")):
        plan = adapter.load(path)
        entries = [json.loads(line) for line in json.loads(path.read_text())["ledger"]]
        completed = [entry["seq"] for entry in entries if entry["outcome"] == "completed"]
        for number, run in zip(completed, plan.runs, strict=True):
            want[f"{plan.name}.{number}.jsonl.gz"] = plan.test, dict(zip(plan.cases, run, strict=True))
    answers = {test: {row["case"]: row["answer"] for row in study_eval.read_rows(study_eval.ROOT / item["file"])} for test, item in config["tests"].items()}
    graded, wrong = 0, []
    for name, data in raw_files(args.raw):
        test, receipt = want.pop(name, (None, None))
        if test is None:      # a failed run has raw answers, but no results
            continue
        found = grades(data, config["tests"][test]["kind"], answers[test])
        graded += len(found)
        wrong += [f"{name}: {case}" for case in receipt if found.get(case) != receipt[case]]
    for name in want:
        print(f"no raw answers for {name}")
    for line in wrong[:20]:
        print(f"another grade than in the receipt file: {line}")
    print(f"{graded:,} answers graded again, {len(wrong)} of them differ from the receipt files, {len(want)} runs have no raw answers")
    return int(bool(wrong or want or not graded))


if __name__ == "__main__":
    raise SystemExit(main())
