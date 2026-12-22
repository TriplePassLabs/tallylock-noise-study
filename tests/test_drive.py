"""The driver: which runs are made, resuming, stopping, the server watch and what reaches the screen."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import tarfile

import pytest

import chat_template
import drive

FAKE = [sys.executable, str(Path(__file__).resolve().parent / "fake_tallylock.py")]
FACTS = {"commit": "c1", "gpu": "NVIDIA L4", "started": "2026-12-21T00:00:00Z"}


class NoServer:
    """Stands in for drive.Server; keeps the order of the models."""
    order = []

    def __init__(self, model, work):
        self.starts, self.url = 1, "http://127.0.0.1:9"
        NoServer.order.append(model)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A copy of the study with 3 runs an arm, 2 models and an eval.py that notes each call."""
    root = tmp_path / "study"
    shutil.copytree(drive.ROOT, root, ignore=shutil.ignore_patterns(".git", ".tallylock", "raw", "state.json", "work"))
    config = json.loads((root / "study.json").read_text())
    config["models"] = {name: config["models"][name] for name in ("qwen3-1.7b", "olmo-2-1b")}
    for arm in config["arms"].values():
        arm["runs"] = 3
    (root / "study.json").write_text(json.dumps(config))
    (root / "eval.py").write_text(
        "import pathlib, sys\n"
        "out = pathlib.Path('results.jsonl'); out.unlink(missing_ok=True)\n"
        "open('calls.txt', 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
        "raise SystemExit(1) if pathlib.Path('break').exists() else out.write_text('{}') and None\n")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "python").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", f"{fake_bin}:/usr/bin:/bin")
    monkeypatch.setattr(drive, "ROOT", root)
    monkeypatch.setattr(drive, "need_commit", lambda commit: None)      # these copies are no git checkouts
    NoServer.order = []
    return root


def calls(root):
    path = root / "calls.txt"
    return path.read_text().splitlines() if path.exists() else []


def study(root, work, facts=FACTS, resume=None):
    return drive.Study(work, facts, resume, FAKE)


def test_the_real_study_has_fifteen_plans():
    config = json.loads((Path(drive.__file__).parent / "study.json").read_text())
    found = drive.plans(config)
    assert len(found) == 15 and sum(plan["runs"] for plan in found) == 5 * (20 + 20 + 10)
    assert found[0]["argv"][-1] == "{seed}" and found[0]["argv"][:2] == ["python", "eval.py"]
    assert [plan["model"] for plan in found] == sorted((plan["model"] for plan in found), key=list(config["models"]).index)


def test_every_run_is_made_once_and_no_score_is_shown(checkout, tmp_path, capfd):
    one = study(checkout, tmp_path / "work")
    assert drive.run_all(one, None, 2, None, NoServer) is True
    made = calls(checkout)
    assert len(made) == len(set(made)) == 2 * 3 * 3
    assert "--test gsm8k --model qwen3-1.7b --arm main --seed 3" in made
    assert NoServer.order == ["qwen3-1.7b", "olmo-2-1b"]
    assert one.state["plans"]["gsm8k.olmo-2-1b.greedy"]["completed"] == 3
    shown = capfd.readouterr()
    assert "3 of 3 runs recorded" in shown.out and "secret-score" not in shown.out + shown.err
    assert b"secret-score" in (tmp_path / "work/logs/tallylock.log").read_bytes()
    drive.export_all(one)
    assert len(list((tmp_path / "work/receipts").iterdir())) == 6


def test_a_new_session_goes_on_where_the_ledgers_end(checkout, tmp_path, monkeypatch):
    flag = tmp_path / "STOP"
    monkeypatch.setenv("COLAB_JOB_STOP_FILE", str(flag))
    first = study(checkout, tmp_path / "work")
    real = drive.Study.run

    def run_then_stop(self, plan, count):
        real(self, plan, count)
        flag.touch()

    monkeypatch.setattr(drive.Study, "run", run_then_stop)
    assert drive.run_all(first, None, 2, None, NoServer) is False
    assert calls(checkout) == [f"--test gsm8k --model qwen3-1.7b --arm main --seed {seed}" for seed in (1, 2)]
    # The machine is lost here: nothing marks the session as ended, and only state.tar survives.
    with tarfile.open(tmp_path / "work/state.tar") as archive:
        assert ".tallylock" in archive.getnames() and "state.json" in archive.getnames()
    shutil.rmtree(checkout / ".tallylock")
    (checkout / "state.json").unlink()
    (checkout / "calls.txt").unlink()
    flag.unlink()
    monkeypatch.setattr(drive.Study, "run", real)
    second = study(checkout, tmp_path / "work2", resume=tmp_path / "work/state.tar")
    assert drive.run_all(second, None, 2, None, NoServer) is True
    made = calls(checkout)
    assert made[0] == "--test gsm8k --model qwen3-1.7b --arm main --seed 3" and len(made) == len(set(made)) == 16
    assert [item["ended"] for item in second.state["sessions"]] == ["lost", None]


def test_failed_runs_count_and_are_not_made_again(checkout, tmp_path):
    (checkout / "break").touch()
    one = study(checkout, tmp_path / "work")
    assert drive.run_all(one, ["olmo-2-1b"], 4, None, NoServer) is True
    assert len(calls(checkout)) == 9
    assert one.state["plans"]["mmlu_pro.olmo-2-1b.main"] == {
        "plan_id": one.state["plans"]["mmlu_pro.olmo-2-1b.main"]["plan_id"], "runs": 3, "recorded": 3, "completed": 0, "failed": 3}


def test_another_commit_is_refused(checkout, tmp_path):
    study(checkout, tmp_path / "work").end("stopped as asked")
    with pytest.raises(SystemExit, match="one commit"):
        study(checkout, tmp_path / "work", {**FACTS, "commit": "c2"})


def test_all_runs_of_one_model_are_made_on_one_kind_of_gpu(checkout, tmp_path):
    other = {**FACTS, "gpu": "NVIDIA A100-SXM4-40GB"}
    first = study(checkout, tmp_path / "work")
    real = drive.plans(first.config, ["qwen3-1.7b"])[0]
    first.keep_gpu("qwen3-1.7b")
    first.run(real, 1)
    first.end("stopped as asked")
    with pytest.raises(SystemExit, match="qwen3-1.7b began on a NVIDIA L4, and this is a NVIDIA A100"):
        drive.run_all(study(checkout, tmp_path / "work", other), ["qwen3-1.7b"], 4, None, NoServer)
    assert len(calls(checkout)) == 1
    # Another model may use another kind, and the first model goes on where its kind is.
    assert drive.run_all(study(checkout, tmp_path / "work", other), ["olmo-2-1b"], 4, None, NoServer) is True
    last = study(checkout, tmp_path / "work")
    assert drive.run_all(last, ["qwen3-1.7b"], 4, None, NoServer) is True
    assert last.state["gpus"] == {"qwen3-1.7b": "NVIDIA L4", "olmo-2-1b": "NVIDIA A100-SXM4-40GB"}
    assert len(calls(checkout)) == len(set(calls(checkout))) == 18


def test_a_model_without_a_recorded_run_may_start_on_another_gpu(checkout, tmp_path):
    first = study(checkout, tmp_path / "work")
    first.keep_gpu("olmo-2-1b")
    first.end("error: SystemExit")
    second = study(checkout, tmp_path / "work", {**FACTS, "gpu": "NVIDIA A100-SXM4-40GB"})
    second.keep_gpu("olmo-2-1b")
    assert second.state["gpus"] == {"olmo-2-1b": "NVIDIA A100-SXM4-40GB"}


def test_a_time_limit_starts_no_new_batch(checkout, tmp_path):
    assert drive.run_all(study(checkout, tmp_path / "work"), None, 2, 0.0, NoServer) is False
    assert calls(checkout) == [] and NoServer.order == []


def test_the_server_is_started_again_when_it_dies(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    port_file = tmp_path / "count"
    script = ("import http.server, pathlib, sys, threading, os\n"
              f"p = pathlib.Path({str(port_file)!r}); n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n))\n"
              "class H(http.server.BaseHTTPRequestHandler):\n"
              " def do_GET(self): self.send_response(200); self.end_headers()\n"
              " def log_message(self, *a): pass\n"
              "s = http.server.HTTPServer(('127.0.0.1', 18123), H)\n"
              "threading.Timer(4, lambda: os._exit(3)).start() if n == 1 else None\n"
              "s.serve_forever()\n")
    monkeypatch.setattr(drive, "PORT", 18123)
    monkeypatch.setattr(drive, "POLL", 0.1)
    with drive.Server("qwen3-1.7b", tmp_path, [sys.executable, "-c", script]) as server:
        assert server.starts == 1
        end = drive.time.monotonic() + 20
        while server.starts == 1 and drive.time.monotonic() < end:
            drive.time.sleep(0.1)
        server.wait()
        assert server.starts == 2 and server.healthy()
    assert not server.healthy()


def test_the_date_in_a_template_is_fixed():
    day = datetime(2026, 12, 21)
    assert chat_template.freeze('{%- set today = strftime_now("%d %B %Y") -%}', day) == '{%- set today = "21 December 2026" -%}'
    assert chat_template.freeze("{{ messages }}", day) == "{{ messages }}"
    with pytest.raises(ValueError):
        chat_template.freeze("{{ strftime_now(form) }}", day)


def test_title_and_setup_tell_a_reader_what_was_run():
    config = json.loads((Path(drive.__file__).parent / "study.json").read_text())
    plans = {plan["name"]: plan for plan in drive.plans(config)}
    assert drive.title(config, plans["gsm8k.qwen3-1.7b.main"]) == "Qwen3-1.7B on GSM8K, temperature 0.7"
    assert drive.title(config, plans["gsm8k.qwen3-1.7b.greedy"]) == "Qwen3-1.7B on GSM8K, temperature 0"
    machine = {"commit": "1f" * 20, "gpu": "NVIDIA L4", "versions": {"vllm": "0.35.0", "torch": "2.14.0+cu130", "transformers": "5.25.1", "python": "3.12.3"}}
    setup = drive.setup(config, plans["mmlu_pro.olmo-2-1b.main"], machine)
    assert setup["dataset"]["name"] == "MMLU-Pro, 1,000 questions (TIGER-Lab/MMLU-Pro)"
    assert setup["model"] == {"name": "allenai/OLMo-2-0425-1B-Instruct", "revision": config["models"]["olmo-2-1b"]["revision"]}
    assert setup["harness"] == {"name": "tallylock-noise-study eval.py", "version": "1f" * 20}
    assert setup["decoding"]["temperature"] == "0.7" and setup["decoding"]["max_tokens"] == 2800 and setup["decoding"]["thinking"] is False
    assert setup["notes"].startswith("Server: vllm 0.35.0, torch 2.14.0+cu130, transformers 5.25.1, on one NVIDIA L4. Number format bfloat16")
    # Main and greedy runs differ in their setup, and so do runs on two kinds of GPU.
    assert drive.setup(config, plans["gsm8k.olmo-2-1b.greedy"], machine) != drive.setup(config, plans["gsm8k.olmo-2-1b.main"], machine)
    assert drive.setup(config, plans["mmlu_pro.olmo-2-1b.main"], {**machine, "gpu": "NVIDIA A100-SXM4-40GB"}) != setup


def test_only_the_pinned_tallylock_wheel_is_accepted(checkout, tmp_path):
    wheel = tmp_path / "tallylock-0.3.0b1-py3-none-any.whl"
    wheel.write_bytes(b"some bytes")
    with pytest.raises(SystemExit, match="not the pinned wheel of TallyLock 0.3.0b1"):
        drive.need_wheel(wheel)
    config = json.loads((checkout / "study.json").read_text())
    config["tallylock"]["wheel_sha256"] = drive.sha256(wheel)
    (checkout / "study.json").write_text(json.dumps(config))
    drive.need_wheel(wheel)


def test_a_changed_checkout_is_refused(tmp_path, monkeypatch):
    git = lambda *arguments: drive.shell(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *arguments], cwd=tmp_path)
    (tmp_path / "eval.py").write_text("one\n")
    (tmp_path / ".gitignore").write_text("raw/\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "one")
    commit = git("rev-parse", "HEAD")
    monkeypatch.setattr(drive, "ROOT", tmp_path)
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "answers.gz").write_text("ignored files do not matter")
    drive.need_commit(commit)
    with pytest.raises(SystemExit, match="this checkout is at"):
        drive.need_commit("0" * 40)
    (tmp_path / "eval.py").write_text("two\n")
    with pytest.raises(SystemExit, match="not exactly commit(.|\n)*eval.py"):
        drive.need_commit(commit)
    git("checkout", "-q", "--", "eval.py")
    (tmp_path / "prompt.txt").write_text("a file the commit does not have")
    with pytest.raises(SystemExit, match="not exactly commit(.|\n)*prompt.txt"):
        drive.need_commit(commit)


def test_a_receipt_file_that_fails_its_check_ends_the_export(checkout, tmp_path):
    one = study(checkout, tmp_path / "work")
    assert drive.run_all(one, ["olmo-2-1b"], 4, None, NoServer) is True
    drive.export_all(one)
    (checkout / "spoil").touch()
    with pytest.raises(SystemExit, match="gsm8k.olmo-2-1b.greedy does not pass tallylock verify"):
        drive.export_all(one)
