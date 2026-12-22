"""Run the study on one GPU machine, and pick it up again after a lost session.

    python drive.py locks  --tallylock CMD             write locks/*.json (once, before the first run, and commit them)
    python drive.py smoke  --work DIR                  40 smoke questions a test, 2 seeds, every model, no TallyLock
    python drive.py run    --work DIR --wheel WHEEL    every run of the study that the ledgers do not hold yet
    python drive.py export --work DIR --wheel WHEEL    refresh the timestamps and write one receipt file a plan

--resume FILE unpacks the state.tar of an earlier session first. The ledgers in it say how many runs each plan has,
so a run that is recorded is never repeated and a run that is not recorded is made. A run that was cut off by a lost
machine has no ledger line; nobody saw its score, and its number is used again. state.json lists every session.
Scores go to the ledgers and to logs/, never to the screen.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request

import fetch_wheels

ROOT = Path(__file__).resolve().parent
PORT = 8000
PROFILE = "cases-jsonl-v1"
STARTS = 6                  # server starts a model may take before the session ends
START_SECONDS = 900         # one start, the model download included
RUN_SECONDS = 7200          # one run of one test
POLL = 2
BEAT = 30                   # a long step says something this often


def say(text: str) -> None:
    print(f"{datetime.now(timezone.utc):%H:%M:%S} {text}", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


def tail(path: Path, lines: int = 1, width: int = 200) -> str:
    """The last lines of a log that hold text, safe to print."""
    try:
        with open(path, "rb") as file:
            file.seek(max(0, path.stat().st_size - 65536))
            found = [line for line in re.split(r"[\r\n]+", file.read().decode("utf-8", "replace")) if line.strip()]
    except OSError:
        return "(no log)"
    return "\n".join(line[-width:] if lines == 1 else line[:width] for line in found[-lines:]) or "(the log is empty)"


def kill_group(process) -> None:
    """End a process and everything it started: ask first, then force."""
    for number, patience in ((signal.SIGTERM, 20), (signal.SIGKILL, 20)):
        try:
            os.killpg(process.pid, number)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            process.wait(patience)
        except subprocess.TimeoutExpired:
            continue


def step(name: str, command: list, limit: float, work: Path, **options) -> None:
    """One long command. It says when it starts, says its last log line every BEAT seconds, ends after limit seconds at
    the latest, and shows the end of its log when it fails."""
    log, started = work / "logs" / f"{name}.log", time.monotonic()
    say(f"{name}: started, at most {limit:.0f} s")
    with open(log, "wb") as out:
        process = subprocess.Popen([str(part) for part in command], stdout=out, stderr=subprocess.STDOUT, start_new_session=True, **options)
    said = started
    while process.poll() is None:
        now = time.monotonic()
        if now - started > limit:
            kill_group(process)
            raise SystemExit(f"{name}: stopped after its limit of {limit:.0f} s. Its log ends:\n{tail(log, 15)}")
        if now - said >= BEAT:
            said = now
            say(f"{name}: {now - started:.0f} s, {tail(log)}")
        time.sleep(min(POLL, 0.5))
    if process.returncode:
        raise SystemExit(f"{name}: failed with code {process.returncode}. Its log ends:\n{tail(log, 15)}")
    say(f"{name}: done in {time.monotonic() - started:.0f} s")


def metric(text: str, name: str) -> float | None:
    """The sum of one Prometheus metric over its labels."""
    found = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9.eE+-]+)$", text, re.M)
    return sum(map(float, found)) if found else None


class Pulse:
    """Says every so often what the server is doing while a run goes on. It knows no scores."""

    def __init__(self, url: str, name: str, every: float):
        self.url, self.name, self.every, self.over = url, name, every, threading.Event()

    def __enter__(self):
        threading.Thread(target=self.loop, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.over.set()

    def loop(self) -> None:
        last = None
        while not self.over.wait(self.every):
            try:
                text = urllib.request.urlopen(f"{self.url}/metrics", timeout=10).read().decode()
                now = (time.monotonic(), metric(text, "vllm:generation_tokens_total") or 0)
                speed = "" if last is None else f", {(now[1] - last[1]) / (now[0] - last[0]):.0f} tokens a second"
                say(f"{self.name}: {metric(text, 'vllm:num_requests_running') or 0:.0f} requests running{speed}")
                last = now
            except OSError as error:
                say(f"{self.name}: the server gives no metrics ({type(error).__name__})")


def plans(config: dict, models=None) -> list[dict]:
    """Every plan in running order: all of one model's runs together, so its server starts once."""
    return [{"name": f"{test}.{model}.{arm}", "test": test, "model": model, "arm": arm, "runs": sampling["runs"],
             "argv": ["python", "eval.py", "--test", test, "--model", model, "--arm", arm, "--seed", "{seed}"]}
            for model in config["models"] if models is None or model in models
            for arm, sampling in config["arms"].items() for test in sampling["tests"]]


def questions(path: Path) -> int:
    return sum(1 for line in path.read_bytes().split(b"\n") if line)


def title(config: dict, plan: dict) -> str:
    """The title of a plan's receipt file, for a reader who sees nothing else."""
    arm = config["arms"][plan["arm"]]
    return f"{config['models'][plan['model']]['repo'].split('/')[1]} on {config['tests'][plan['test']]['title']}, temperature {arm['temperature']}"


def setup(config: dict, plan: dict, machine: dict) -> dict:
    """The tallylock.setup.v1 facts of one plan, from study.json, the files it names and the machine. They are part of the
    plan, so TallyLock never counts runs on another kind of GPU, or with other server versions, in the same plan."""
    test, model, arm = (config[kind][plan[key]] for kind, key in (("tests", "test"), ("models", "model"), ("arms", "arm")))
    data, server, versions = ROOT / test["file"], config["server"], machine.get("versions", {})
    software = ", ".join(f"{name} {versions.get(name, 'not recorded')}" for name in ("vllm", "torch", "transformers"))
    return {"dataset": {"name": f"{test['title']}, {questions(data):,} questions ({test['dataset']})", "version": test["revision"],
                        "sha256": sha256(data)},
            "harness": {"name": "tallylock-noise-study eval.py", "version": machine["commit"]},
            "model": {"name": model["repo"], "revision": model["revision"]},
            "prompt_template_sha256": sha256(ROOT / test["prompt"]),
            "decoding": {"temperature": arm["temperature"], "top_p": arm["top_p"], "max_tokens": test["max_tokens"],
                         "thinking": config["request"]["enable_thinking"], "seed": "one per question, from the run number"},
            "notes": f"Server: {software}, on one {machine.get('gpu') or 'unknown GPU'}. Number format {server['dtype']}, context "
                     f"{server['max_model_len']:,} tokens, at most {server['max_num_seqs']} questions at the same time. Each question is one "
                     "user message in the model's own chat template, without a system message. The plan of the study is PLAN.md."}


def need_commit(commit: str) -> None:
    """The runs use the plan, the code and the prompts of one commit, exactly as they are in it."""
    head = shell(["git", "rev-parse", "HEAD"], cwd=ROOT)
    if head != commit:
        raise SystemExit(f"the setup names commit {commit}, and this checkout is at {head}")
    changed = shell(["git", "status", "--porcelain"], cwd=ROOT)
    if changed:
        raise SystemExit(f"this checkout is not exactly commit {commit}:\n{changed}")


def find_plan(argv: list[str]) -> str | None:
    """The ID of the plan in .tallylock that has this command template, or None before its first run."""
    found = []
    for path in sorted((ROOT / ".tallylock" / "plans").glob("*/manifest.json")):
        if json.loads(path.read_bytes())["metadata"]["tallylock_plan"]["argv"] == argv:
            found.append(path.parent.name)
    if len(found) > 1:
        raise SystemExit(f"two plans hold {shlex.join(argv)}: the commit, a config file or the lock changed. "
                         "Use the commit the first runs were made with.")
    return found[0] if found else None


def outcomes(plan_id: str | None) -> list[str]:
    """The outcome of every recorded run of a plan, in order."""
    path = ROOT / ".tallylock" / "plans" / str(plan_id) / "ledger.jsonl"
    return [json.loads(line)["outcome"] for line in path.read_bytes().splitlines()] if path.is_file() else []


class Server:
    """The model server, started again when it dies, so a crash costs the run it hit and no more."""

    def __init__(self, model: str, work: Path, command=None):
        self.model, self.url = model, f"http://127.0.0.1:{PORT}"
        self.command = command or ["bash", str(ROOT / "serve.sh"), model, str(PORT)]
        self.log_path = work / "logs" / f"server.{model}.log"
        self.log = open(self.log_path, "ab")
        self.starts, self.wanted, self.process = 0, True, None

    def __enter__(self):
        self.launch()
        threading.Thread(target=self.watch, daemon=True).start()
        self.wait()
        return self

    def launch(self) -> None:
        self.starts += 1
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def watch(self) -> None:
        while self.wanted:
            if self.process.poll() is not None and self.wanted and self.starts < STARTS:
                say(f"the {self.model} server stopped with code {self.process.returncode}; start {self.starts + 1}")
                self.launch()
            time.sleep(POLL)

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=5) as reply:
                return reply.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def wait(self) -> None:
        started = said = time.monotonic()
        while not self.healthy():
            now = time.monotonic()
            if now - started > START_SECONDS or (self.starts >= STARTS and self.process.poll() is not None):
                self.close()
                raise SystemExit(f"the {self.model} server does not start: {self.starts} starts in {now - started:.0f} s. "
                                 f"Its log ends:\n{tail(self.log_path, 25)}")
            if now - said >= BEAT:
                said = now
                say(f"{self.model} server: {now - started:.0f} s, start {self.starts}, {tail(self.log_path)}")
            time.sleep(POLL)
        say(f"{self.model} server: ready after {time.monotonic() - started:.0f} s")

    def close(self) -> None:
        self.wanted = False
        kill_group(self.process)
        self.log.close()

    def __exit__(self, *_):
        self.close()


def shell(command: list, **options) -> str:
    return subprocess.run([str(part) for part in command], check=True, text=True, stdout=subprocess.PIPE, timeout=300, **options).stdout.strip()


def need_uv() -> None:
    if shutil.which("uv") is None:
        shell([sys.executable, "-m", "pip", "install", "-q", "uv==0.14.0"])


def need_wheel(wheel: Path) -> None:
    """All runs are recorded with one TallyLock, the wheel that study.json names by its hash."""
    want = json.loads((ROOT / "study.json").read_text())["tallylock"]
    if sha256(wheel) != want["wheel_sha256"]:
        raise SystemExit(f"{wheel.name} is not the pinned wheel of TallyLock {want['version']}: its SHA-256 is {sha256(wheel)}")


def server_environment(work: Path, home: Path) -> Path:
    """The pinned server environment: the wheels first, over many connections, then an install that uses no network."""
    environment, wheels = home / "server", home / "wheels"
    if not (environment / "done").exists():
        fetch_wheels.fetch(json.loads((ROOT / "wheels.json").read_text()), wheels, 1200, say)
        shell(["uv", "venv", "-q", "--clear", "--python", "3.12", environment])
        step("server-install", ["uv", "pip", "install", "--python", environment / "bin" / "python", "--no-index", "--find-links",
             wheels, "--require-hashes", "-r", ROOT / "requirements-server.txt"], 600, work)
        (environment / "done").touch()
        shutil.rmtree(wheels)
    return environment


def server_facts(environment: Path, work: Path) -> dict:
    """The versions the server really has; the first import of torch is slow, so this is a step of its own."""
    out = work / "versions.json"
    step("server-versions", [environment / "bin" / "python", "-c",
         "import json,sys,torch,transformers,importlib.metadata as m; json.dump({'python': sys.version.split()[0], "
         "'torch': torch.__version__, 'cuda': torch.version.cuda, 'vllm': m.version('vllm'), "
         "'transformers': transformers.__version__}, open(sys.argv[1], 'w'))", out], 300, work)
    return json.loads(out.read_text())


def prepare(work: Path, wheel: Path | None, server: bool = True) -> dict:
    """Build the pinned environments once, beside the work folder, and return the facts of this machine."""
    home = work.parent / "environments"
    home.mkdir(exist_ok=True)
    facts = {"started": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}", "commit": shell(["git", "rev-parse", "HEAD"], cwd=ROOT)}
    if server:
        facts["gpu"], facts["driver"], facts["gpu_memory_mib"] = shell(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]).split(", ")
        say(f"{facts['gpu']}, {facts['gpu_memory_mib']} MiB")
    need_uv()
    if server:
        os.environ["VLLM_ENV"] = str(home / "server")
        facts["versions"] = server_facts(server_environment(work, home), work)
    environment = home / "eval"
    shell(["uv", "venv", "-q", "--clear", "--python", "3.12", environment])
    if wheel is not None:
        need_wheel(wheel)
        step("tallylock-install", ["uv", "pip", "install", "--python", environment / "bin" / "python", wheel], 300, work)
        facts["wheel"] = {"name": wheel.name, "sha256": sha256(wheel)}
        facts["tallylock"] = shell([environment / "bin" / "tallylock", "--version"])
    os.environ["PATH"] = f"{environment / 'bin'}{os.pathsep}{os.environ['PATH']}"
    return facts


class Study:
    """The recorded state of the study on this machine: the ledgers in .tallylock plus one progress file."""

    def __init__(self, work: Path, facts: dict, resume: Path | None = None, tallylock=("tallylock",)):
        self.work, self.tallylock = work, list(tallylock)
        self.config = json.loads((ROOT / "study.json").read_text())
        (work / "logs").mkdir(parents=True, exist_ok=True)
        (work / "receipts").mkdir(exist_ok=True)
        if resume is not None:
            if (ROOT / ".tallylock").exists():
                raise SystemExit("this checkout already has runs; resume only into a fresh one")
            with tarfile.open(resume) as archive:
                archive.extractall(ROOT, filter="data")
        path = ROOT / "state.json"
        self.state = json.loads(path.read_text()) if path.is_file() else {"format": "noise-study.state.v1", "sessions": [], "plans": {}}
        before = self.state["sessions"]
        if any(item["commit"] != facts["commit"] for item in before):
            raise SystemExit("the study runs from one commit, and this is another one")
        if before and before[-1].get("ended") is None:
            before[-1]["ended"] = "lost"
        before.append({**facts, "ended": None})

    def refresh(self, plan: dict) -> int:
        """Bring the progress file in line with the plan's ledger and give the number of recorded runs."""
        plan_id = find_plan(plan["argv"])
        found = outcomes(plan_id)
        self.state["plans"][plan["name"]] = {
            "plan_id": plan_id, "runs": plan["runs"], "recorded": len(found), "completed": found.count("completed"),
            "failed": len(found) - found.count("completed")}
        return len(found)

    def keep_gpu(self, model: str) -> None:
        """All runs of one model are made on one kind of GPU. The session that makes its first run decides which."""
        gpus, here = self.state.setdefault("gpus", {}), self.state["sessions"][-1].get("gpu")
        if any(self.refresh(plan) for plan in plans(self.config, [model])) and gpus.get(model, here) != here:
            raise SystemExit(f"the runs of {model} began on a {gpus[model]}, and this is a {here}")
        gpus[model] = here

    def save(self) -> None:
        """Write state.json, then state.tar whole: the ledgers, the raw answers and the progress file."""
        write_json(ROOT / "state.json", self.state)
        temporary = self.work / "state.tar.part"
        with tarfile.open(temporary, "w") as archive:
            for name in (".tallylock", "raw", "state.json"):
                if (ROOT / name).exists():
                    archive.add(ROOT / name, arcname=name)
        os.replace(temporary, self.work / "state.tar")

    def end(self, reason: str) -> None:
        self.state["sessions"][-1]["ended"] = reason
        self.save()

    def call(self, *arguments, limit: float = 900) -> dict:
        """One TallyLock command; its report goes to logs/tallylock.log, because it holds scores."""
        process = subprocess.Popen([*self.tallylock, *map(str, arguments)], cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            kill_group(process)
            raise SystemExit(f"tallylock {arguments[0]} was stopped after its limit of {limit:.0f} s") from None
        with open(self.work / "logs" / "tallylock.log", "ab") as log:
            log.write(shlex.join(map(str, arguments)).encode() + b"\n" + stderr + stdout + b"\n")
        try:
            return json.loads(stdout.splitlines()[-1])
        except (ValueError, IndexError):
            raise SystemExit(f"tallylock {arguments[0]} gave no report (exit {process.returncode}); see logs/tallylock.log") from None

    def run(self, plan: dict, count: int) -> None:
        """Up to count more runs of a plan through TallyLock."""
        folder = self.work / "setups"
        folder.mkdir(exist_ok=True)
        facts = setup(self.config, plan, self.state["sessions"][-1])
        need_commit(facts["harness"]["version"])
        write_json(folder / f"{plan['name']}.json", facts)
        before = len(outcomes(find_plan(plan["argv"])))
        report = self.call("run", "--lock", f"locks/{plan['test']}.json", "--import", f"{PROFILE}:results.jsonl",
                           "--config", "study.json", "--setup", folder / f"{plan['name']}.json", "--max-attempts", plan["runs"],
                           "--repeat", count, "--", *plan["argv"], limit=RUN_SECONDS * count)
        if len(outcomes(find_plan(plan["argv"]))) <= before:
            raise SystemExit(f"tallylock recorded no run of {plan['name']}: {report.get('message', report.get('code'))}")


def stop_asked(end: float | None) -> bool:
    flag = os.environ.get("COLAB_JOB_STOP_FILE")
    return bool(flag and Path(flag).exists()) or (end is not None and time.monotonic() > end)


def run_all(study: Study, models, batch: int, end: float | None, server=Server) -> bool:
    """Make every run that is not recorded yet. False when it stopped early because it was asked to."""
    todo = plans(study.config, models)
    for plan in todo:
        if study.refresh(plan):
            study.call("refresh", "--plan", study.state["plans"][plan["name"]]["plan_id"])
    study.save()
    for model in dict.fromkeys(plan["model"] for plan in todo):
        mine = [plan for plan in todo if plan["model"] == model and study.refresh(plan) < plan["runs"]]
        if not mine:
            continue
        if stop_asked(end):
            return False
        study.keep_gpu(model)
        say(f"starting the {model} server")
        with server(model, study.work) as running:
            for plan in mine:
                while (recorded := study.refresh(plan)) < plan["runs"]:
                    if stop_asked(end):
                        return False
                    started = time.monotonic()
                    with Pulse(running.url, plan["name"], 10 * BEAT):
                        study.run(plan, min(batch, plan["runs"] - recorded))
                    now = study.refresh(plan)
                    study.state["sessions"][-1].setdefault("server_starts", {})[model] = running.starts
                    study.save()
                    item = study.state["plans"][plan["name"]]
                    say(f"{plan['name']}: {now} of {plan['runs']} runs recorded, {item['failed']} failed, "
                        f"{(time.monotonic() - started) / (now - recorded):.0f} s a run")
    return True


def export_all(study: Study) -> None:
    """One receipt file for each plan that has runs, each checked with tallylock verify; later exports pick up finished Bitcoin
    timestamps."""
    folder = study.work / "receipts"
    for plan in plans(study.config):
        if study.refresh(plan):
            plan_id = study.state["plans"][plan["name"]]["plan_id"]
            study.call("refresh", "--plan", plan_id)
            out = folder / f"{plan['name']}.tallylock.json"
            out.unlink(missing_ok=True)
            study.call("export", plan_id, "--format", "receipt", "--out", out, "--label-title", title(study.config, plan),
                       "--label-submitted-by", study.config["submitted_by"], "--label-link", study.config["repository"])
            if not out.is_file():
                raise SystemExit(f"no receipt file for {plan['name']}; see logs/tallylock.log")
            report = study.call("verify", out)
            if (report.get("code"), report.get("integrity"), (report.get("import") or {}).get("state")) != (0, "intact", "consistent"):
                raise SystemExit(f"the receipt file of {plan['name']} does not pass tallylock verify; see logs/tallylock.log")
    say(f"{len(list(folder.iterdir()))} receipt files in {folder.name}/, all of them pass tallylock verify")


def make_locks(config: dict, tallylock: list[str]) -> None:
    """locks/TEST.json: the case list of each test, made by TallyLock itself from the question files."""
    (ROOT / "locks").mkdir(exist_ok=True)
    for name, test in config["tests"].items():
        ids = ROOT / "locks" / f"{name}.cases.json"
        rows = [json.loads(line) for line in (ROOT / test["file"]).read_bytes().split(b"\n") if line]
        ids.write_text(json.dumps([row["case"] for row in rows]))
        out = ROOT / "locks" / f"{name}.json"
        out.unlink(missing_ok=True)
        shell([*tallylock, "lock", "new", "--profile", PROFILE, "--cases", ids, "--name", f"{test['title']}, {len(rows):,} questions",
               "--tool-ref", f"{test['dataset']}@{test['revision']}", "--content-sha256", sha256(ROOT / test["file"]), "--out", out])
        ids.unlink()
        say(f"{out.relative_to(ROOT)} written")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["locks", "smoke", "run", "export"])
    parser.add_argument("--work", type=Path, default=ROOT.parent / "work")
    parser.add_argument("--wheel", type=Path, help="the TallyLock wheel to install")
    parser.add_argument("--tallylock", default="tallylock", help="for locks: the TallyLock command")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--models", help="only these, separated by commas")
    parser.add_argument("--batch", type=int, default=4, help="runs between two saves")
    parser.add_argument("--seeds", type=int, default=2, help="for smoke only: seeds a test")
    parser.add_argument("--tests", help="for smoke only: only these tests, separated by commas")
    parser.add_argument("--dtype", help="for smoke only: another number format, for example float16 on a T4")
    parser.add_argument("--hours", type=float, help="start no new batch after this long")
    args = parser.parse_args(argv)
    config = json.loads((ROOT / "study.json").read_text())
    models = args.models.split(",") if args.models else None
    if models and not set(models) <= set(config["models"]):
        parser.error(f"models are {', '.join(config['models'])}")
    tests = args.tests.split(",") if args.tests else None
    if tests and (args.action != "smoke" or not set(tests) <= set(config["tests"])):
        parser.error(f"--tests is for the smoke test only, and the tests are {', '.join(config['tests'])}")
    if args.action == "locks":
        make_locks(config, shlex.split(args.tallylock))
        return 0
    end = None if args.hours is None else time.monotonic() + args.hours * 3600
    work = args.work.resolve()
    for name in ("logs", "smoke" if args.action == "smoke" else "receipts"):      # there from the start, so a stopped job has them
        (work / name).mkdir(parents=True, exist_ok=True)
    if args.dtype and args.action != "smoke":
        parser.error("--dtype is for the smoke test only; the study uses the format in study.json")
    if args.action == "smoke":
        import smoke
        if args.dtype:
            os.environ["SMOKE_DTYPE"] = args.dtype
        return smoke.main(config, work, prepare(work, None), models, args.seeds, tests)
    if args.wheel is None:
        parser.error("give --wheel")
    study = Study(work, prepare(work, args.wheel.resolve(), server=args.action == "run"), args.resume)
    finished = True
    if args.action == "run":
        try:
            finished = run_all(study, models, args.batch, end)
        except BaseException as error:
            study.end(f"error: {type(error).__name__}")
            raise
    if finished:
        export_all(study)
    study.end("finished" if finished else "stopped as asked")
    say("done" if finished else "stopped as asked; go on with --resume state.tar")
    return 0 if finished else 3


if __name__ == "__main__":
    raise SystemExit(main())
