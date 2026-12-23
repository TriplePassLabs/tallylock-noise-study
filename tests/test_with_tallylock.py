"""End to end with the real TallyLock 0.3 and a fake model server: lock, run, lose the machine, go on, export, analyse.

Skipped when TallyLock has no cases-jsonl-v1 profile yet or git is missing."""
import base64
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest

pytest.importorskip("tallylock")
from tallylock.imports import lock as locks

import analysis
import drive
import eval as study_eval
import regrade
import tallylock_adapter as adapter
from fake_server import completion, serve
from test_drive import FACTS, NoServer

pytestmark = [pytest.mark.skipif("cases-jsonl-v1" not in locks.PROFILES, reason="needs TallyLock 0.3"),
              pytest.mark.skipif(shutil.which("git") is None, reason="needs git")]
TALLYLOCK = [sys.executable, "-m", "tallylock"]


def git(root, *arguments):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments], cwd=root, check=True, capture_output=True)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """The real study files with 12 questions a test, 2 models and 3 runs an arm, locked and committed."""
    root = tmp_path / "study"
    shutil.copytree(drive.ROOT, root, ignore=shutil.ignore_patterns(".git", ".tallylock", "raw", "state.json", "work", "tests", "locks"))
    config = json.loads((root / "study.json").read_text())
    config["models"] = {name: config["models"][name] for name in ("qwen3-1.7b", "olmo-2-1b")}
    for arm in config["arms"].values():
        arm["runs"] = 3
    (root / "study.json").write_text(json.dumps(config))
    for test in config["tests"].values():
        path = root / test["file"]
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:12]))
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")
    monkeypatch.setattr(drive, "ROOT", root)
    drive.make_locks(config, TALLYLOCK)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "study")
    monkeypatch.setitem(FACTS, "commit", drive.shell(["git", "rev-parse", "HEAD"], cwd=root))
    # No network in tests, so no timestamps.
    real = drive.Study.call
    monkeypatch.setattr(drive.Study, "call", lambda self, *arguments, **options: real(self, *(
        (arguments[0], "--no-tsa", "--no-anchor", *arguments[1:]) if arguments[0] == "run" else arguments), **options)
        if arguments[0] != "refresh" else {})
    return root


def answers(root):
    """A server that is right on most questions, by the question and the seed; olmo is the weaker model."""
    rows = {row["question"].strip(): row for name in ("gsm8k.jsonl", "mmlu_pro_1000.jsonl") for row in study_eval.read_rows(root / "data" / name)}

    def reply(body, attempt):
        text = body["messages"][0]["content"]
        row = next(row for question, row in rows.items() if text.startswith(question))
        level = 90 if body["model"].startswith("qwen") else 40
        right = body["temperature"] == 0 or body["seed"] % 100 < level
        wrong = "1000001" if "options" not in row else "ABCDEFGHIJ"[("ABCDEFGHIJ".index(row["answer"]) + 1) % 10]
        answer = row["answer"] if right else wrong
        return 200, completion(f"Let me see.\nThe answer is {f'({answer})' if 'options' in row else answer}")

    return reply


def test_the_whole_study_in_small(checkout, tmp_path, monkeypatch, capfd):
    flag = tmp_path / "STOP"
    monkeypatch.setenv("COLAB_JOB_STOP_FILE", str(flag))
    with serve(answers(checkout)) as (url, log):
        monkeypatch.setenv("STUDY_SERVER", url)
        first, real = drive.Study(tmp_path / "work", FACTS, None, TALLYLOCK), drive.Study.run
        monkeypatch.setattr(drive.Study, "run", lambda self, plan, count: (real(self, plan, count), flag.touch()))
        assert drive.run_all(first, None, 2, None, NoServer) is False
        monkeypatch.setattr(drive.Study, "run", real)
        flag.unlink()
        # The machine is lost: only state.tar and the commit are left.
        shutil.rmtree(checkout / ".tallylock")
        shutil.rmtree(checkout / "raw")
        (checkout / "state.json").unlink()
        second = drive.Study(tmp_path / "work2", FACTS, tmp_path / "work/state.tar", TALLYLOCK)
        assert drive.run_all(second, None, 2, None, NoServer) is True
        asked = len(log)
    # Every run once: 2 models, 3 plans, 3 runs, 12 questions.
    assert asked == 2 * 3 * 3 * 12
    assert all(item["completed"] == item["recorded"] == 3 for item in second.state["plans"].values()) and len(second.state["plans"]) == 6
    assert len(list((checkout / "raw").iterdir())) == 18
    drive.export_all(second)
    plans = analysis.read(tmp_path / "work2/receipts")
    assert {plan.name for plan in plans} == {plan["name"] for plan in drive.plans(second.config)}
    main = next(plan for plan in plans if plan.name == "gsm8k.olmo-2-1b.main")
    for seed, run in enumerate(main.runs, 1):
        # The receipt holds what the raw answers say.
        rows = {case: passed for case, passed in zip(main.cases, run)}
        assert rows == {row["case"]: int(study_eval.request_seed(seed, "olmo-2-1b", row["case"]) % 100 < 40)
                        for row in study_eval.read_rows(checkout / "data/gsm8k.jsonl")}
    # What a reader sees first: the title, the lock name and the setup.
    shown = json.loads((tmp_path / "work2/receipts/gsm8k.olmo-2-1b.greedy.tallylock.json").read_text())
    assert shown["label"] == {"title": "OLMo-2-0425-1B-Instruct on GSM8K, temperature 0", "submitted_by": "Triple::Pass Labs",
                              "links": ["https://github.com/TriplePassLabs/tallylock-noise-study"]}
    info = json.loads(shown["plan"])["metadata"]["tallylock_plan"]
    assert info["lock"]["set"]["name"] == "GSM8K, 12 questions" and info["setup"]["dataset"]["name"] == "GSM8K, 12 questions (openai/gsm8k)"
    assert "on one NVIDIA L4." in info["setup"]["notes"] and "on one NVIDIA L4." in main.server
    assert info["setup"]["harness"]["version"] == info["head"] == FACTS["commit"] and len(info["head"]) == 40
    greedy = next(plan for plan in plans if plan.name == "gsm8k.olmo-2-1b.greedy")
    assert greedy.recorded == 3 and len({tuple(run) for run in greedy.runs}) == 1      # equal runs are all kept
    assert "pass rate" not in capfd.readouterr().out
    # Every answer graded a second time: no difference, until somebody changes an answer or leaves a run out.
    raw, receipts = checkout / "raw", tmp_path / "work2/receipts"
    assert regrade.main([str(raw), str(receipts)]) == 0
    assert "216 answers graded again, 0 of them differ" in capfd.readouterr().out
    changed = raw / "gsm8k.olmo-2-1b.main.2.jsonl.gz"
    rows = [json.loads(line) for line in gzip.decompress(changed.read_bytes()).splitlines()]
    index = next(index for index, passed in enumerate(main.runs[1]) if passed)
    row = next(row for row in rows if row["case"] == main.cases[index])
    row["text"] = "The answer is 1000001"
    changed.write_bytes(gzip.compress("".join(json.dumps(row) + "\n" for row in rows).encode()))
    with tarfile.open(tmp_path / "raw.tar", "w") as archive:
        archive.add(raw, "raw")
    assert regrade.main([str(tmp_path / "raw.tar"), str(receipts)]) == 1
    assert f"another grade than in the receipt file: {changed.name}: {row['case']}\n216 answers graded again, 1 of them differ" in capfd.readouterr().out
    changed.unlink()
    assert regrade.main([str(raw), str(receipts)]) == 1
    assert f"no raw answers for {changed.name}\n204 answers graded again, 0 of them differ" in capfd.readouterr().out


def test_the_adapter_agrees_with_the_compare_command(checkout, tmp_path, monkeypatch):
    with serve(answers(checkout)) as (url, _):
        monkeypatch.setenv("STUDY_SERVER", url)
        study = drive.Study(tmp_path / "work", FACTS, None, TALLYLOCK)
        drive.run_all(study, None, 4, None, NoServer)
    drive.export_all(study)
    files = {plan: tmp_path / f"work/receipts/gsm8k.{plan}.main.tallylock.json" for plan in ("qwen3-1.7b", "olmo-2-1b")}
    rules = [rule for rule in adapter.RULES if rule == "exact" or (Path(locks.__file__).parent.parent / "noise.py").is_file()]
    for left, right in (("qwen3-1.7b", "olmo-2-1b"), ("olmo-2-1b", "qwen3-1.7b")):
        base, cand = adapter.load(files[left]), adapter.load(files[right])
        for rule in rules:
            option = ["--rule", rule] if len(rules) > 1 else []
            done = subprocess.run([*TALLYLOCK, "compare", str(files[left]), str(files[right]), "--claims", *option], capture_output=True, env=os.environ)
            report = json.loads(done.stdout)
            assert report["pass_rate"]["state"] == adapter.verdict(rule, base.runs, cand.runs, base.cases), (left, rule)


def test_a_receipt_from_a_changed_file_is_refused(checkout, tmp_path, monkeypatch):
    with serve(answers(checkout)) as (url, _):
        monkeypatch.setenv("STUDY_SERVER", url)
        study = drive.Study(tmp_path / "work", FACTS, None, TALLYLOCK)
        drive.run_all(study, ["olmo-2-1b"], 4, None, NoServer)
    drive.export_all(study)
    path = tmp_path / "work/receipts/gsm8k.olmo-2-1b.main.tallylock.json"
    receipt = json.loads(path.read_text())
    scores = base64.b64decode(receipt["attempts"][0]["score_artifact"])
    assert scores.count(b'"fail"') > 0
    receipt["attempts"][0]["score_artifact"] = base64.b64encode(scores.replace(b'"fail"', b'"pass"', 1)).decode()
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="does not pass its checks"):
        adapter.load(path)
