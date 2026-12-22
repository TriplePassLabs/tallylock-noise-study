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

ROOT = Path(__file__).resolve().parent
PORT = 8000
PROFILE = "cases-jsonl-v1"
STARTS = 6                  # server starts a model may take before the session ends
START_SECONDS = 2400        # one start, the model download included
POLL = 2


def say(text: str) -> None:
    print(f"{datetime.now(timezone.utc):%H:%M:%S} {text}", flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(temporary, path)


def plans(config: dict, models=None) -> list[dict]:
    """Every plan in running order: all of one model's runs together, so its server starts once."""
    return [{"name": f"{test}.{model}.{arm}", "test": test, "model": model, "arm": arm, "runs": sampling["runs"],
             "argv": ["python", "eval.py", "--test", test, "--model", model, "--arm", arm, "--seed", "{seed}"]}
            for model in config["models"] if models is None or model in models
            for arm, sampling in config["arms"].items() for test in sampling["tests"]]


def setup(config: dict, plan: dict) -> dict:
    """The tallylock.setup.v1 facts of one plan, all taken from study.json and the files it names."""
    test, model, arm = (config[kind][plan[key]] for kind, key in (("tests", "test"), ("models", "model"), ("arms", "arm")))
    return {"dataset": {"name": test["dataset"], "version": test["revision"], "sha256": sha256(ROOT / test["file"])},
            "harness": {"name": "tallylock-noise-study eval.py", "version": sha256(ROOT / "eval.py")[:12]},
            "model": {"name": model["repo"], "revision": model["revision"]},
            "prompt_template_sha256": sha256(ROOT / test["prompt"]),
            "decoding": {"temperature": arm["temperature"], "top_p": arm["top_p"], "max_tokens": test["max_tokens"],
                         "thinking": config["request"]["enable_thinking"], "seed": "one per question, from the run number"}}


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
        self.log = open(work / "logs" / f"server.{model}.log", "ab")
        self.environment = {**os.environ, "VLLM_ENV": str(work / "env-server")}
        self.starts, self.wanted, self.process = 0, True, None

    def __enter__(self):
        self.launch()
        threading.Thread(target=self.watch, daemon=True).start()
        self.wait()
        return self

    def launch(self) -> None:
        self.starts += 1
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT,
                                        env=self.environment, start_new_session=True)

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
        end = time.monotonic() + START_SECONDS
        while not self.healthy():
            if time.monotonic() > end or (self.starts >= STARTS and self.process.poll() is not None):
                self.wanted = False
                raise SystemExit(f"the {self.model} server does not start; see logs/server.{self.model}.log")
            time.sleep(POLL)

    def __exit__(self, *_):
        self.wanted = False
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.log.close()


def shell(command: list, **options) -> str:
    return subprocess.run([str(part) for part in command], check=True, text=True, stdout=subprocess.PIPE, **options).stdout.strip()


def prepare(work: Path, wheel: Path | None, server: bool = True) -> dict:
    """Build the pinned environments once and return the facts of this machine."""
    (work / "logs").mkdir(parents=True, exist_ok=True)
    facts = {"started": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}", "commit": shell(["git", "rev-parse", "HEAD"], cwd=ROOT)}
    if shutil.which("uv") is None:
        shell([sys.executable, "-m", "pip", "install", "-q", "uv==0.14.0"])
    if server:
        environment = work / "env-server"
        if not (environment / "done").exists():
            say("building the server environment")
            shell(["uv", "venv", "-q", "--clear", "--python", "3.12", environment])
            shell(["uv", "pip", "install", "-q", "--python", environment / "bin" / "python", "--require-hashes",
                   "-r", ROOT / "requirements-server.txt"])
            (environment / "done").touch()
        facts["gpu"], facts["driver"], facts["gpu_memory_mib"] = shell(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]).split(", ")
        facts["versions"] = json.loads(shell([environment / "bin" / "python", "-c",
            "import json,sys,torch,transformers,importlib.metadata as m; print(json.dumps({'python': sys.version.split()[0], "
            "'torch': torch.__version__, 'cuda': torch.version.cuda, 'vllm': m.version('vllm'), "
            "'transformers': transformers.__version__}))"], stderr=subprocess.DEVNULL))
    environment = work / "env-eval"
    shell(["uv", "venv", "-q", "--clear", "--python", "3.12", environment])
    if wheel is not None:
        shell(["uv", "pip", "install", "-q", "--python", environment / "bin" / "python", wheel])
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
        if resume is not None:
            if (ROOT / ".tallylock").exists():
                raise SystemExit("this checkout already has runs; resume only into a fresh one")
            with tarfile.open(resume) as archive:
                archive.extractall(ROOT, filter="data")
        path = ROOT / "state.json"
        self.state = json.loads(path.read_text()) if path.is_file() else {"format": "noise-study.state.v1", "sessions": [], "plans": {}}
        before = self.state["sessions"]
        if before and facts.get("gpu") and any(item.get("gpu") not in (None, facts["gpu"]) for item in before):
            raise SystemExit(f"the study runs on one kind of GPU, and this is a {facts['gpu']}")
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

    def call(self, *arguments) -> dict:
        """One TallyLock command; its report goes to logs/tallylock.log, because it holds scores."""
        done = subprocess.run([*self.tallylock, *map(str, arguments)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with open(self.work / "logs" / "tallylock.log", "ab") as log:
            log.write(shlex.join(map(str, arguments)).encode() + b"\n" + done.stderr + done.stdout + b"\n")
        try:
            return json.loads(done.stdout.splitlines()[-1])
        except (ValueError, IndexError):
            raise SystemExit(f"tallylock {arguments[0]} gave no report (exit {done.returncode}); see logs/tallylock.log") from None

    def run(self, plan: dict, count: int) -> None:
        """Up to count more runs of a plan through TallyLock."""
        folder = self.work / "setups"
        folder.mkdir(exist_ok=True)
        write_json(folder / f"{plan['name']}.json", setup(self.config, plan))
        before = len(outcomes(find_plan(plan["argv"])))
        report = self.call("run", "--lock", f"locks/{plan['test']}.json", "--import", f"{PROFILE}:results.jsonl",
                           "--config", "study.json", "--setup", folder / f"{plan['name']}.json", "--max-attempts", plan["runs"],
                           "--repeat", count, "--", *plan["argv"])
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
        say(f"starting the {model} server")
        with server(model, study.work) as running:
            for plan in mine:
                while (recorded := study.refresh(plan)) < plan["runs"]:
                    if stop_asked(end):
                        return False
                    started = time.monotonic()
                    study.run(plan, min(batch, plan["runs"] - recorded))
                    now = study.refresh(plan)
                    study.state["sessions"][-1].setdefault("server_starts", {})[model] = running.starts
                    study.save()
                    item = study.state["plans"][plan["name"]]
                    say(f"{plan['name']}: {now} of {plan['runs']} runs recorded, {item['failed']} failed, "
                        f"{(time.monotonic() - started) / (now - recorded):.0f} s a run")
    return True


def export_all(study: Study) -> None:
    """One receipt file for each plan that has runs; later exports pick up finished Bitcoin timestamps."""
    folder = study.work / "receipts"
    folder.mkdir(exist_ok=True)
    for plan in plans(study.config):
        if study.refresh(plan):
            plan_id = study.state["plans"][plan["name"]]["plan_id"]
            study.call("refresh", "--plan", plan_id)
            out = folder / f"{plan['name']}.tallylock.json"
            out.unlink(missing_ok=True)
            study.call("export", plan_id, "--format", "receipt", "--out", out)
            if not out.is_file():
                raise SystemExit(f"no receipt file for {plan['name']}; see logs/tallylock.log")
    say(f"{len(list(folder.iterdir()))} receipt files in {folder.name}/")


def make_locks(config: dict, tallylock: list[str]) -> None:
    """locks/TEST.json: the case list of each test, made by TallyLock itself from the question files."""
    (ROOT / "locks").mkdir(exist_ok=True)
    for name, test in config["tests"].items():
        ids = ROOT / "locks" / f"{name}.cases.json"
        rows = [json.loads(line) for line in (ROOT / test["file"]).read_bytes().split(b"\n") if line]
        ids.write_text(json.dumps([row["case"] for row in rows]))
        out = ROOT / "locks" / f"{name}.json"
        out.unlink(missing_ok=True)
        shell([*tallylock, "lock", "new", "--profile", PROFILE, "--cases", ids, "--name", f"{name}, {len(rows)} questions",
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
    parser.add_argument("--hours", type=float, help="start no new batch after this long")
    args = parser.parse_args(argv)
    config = json.loads((ROOT / "study.json").read_text())
    models = args.models.split(",") if args.models else None
    if models and not set(models) <= set(config["models"]):
        parser.error(f"models are {', '.join(config['models'])}")
    if args.action == "locks":
        make_locks(config, shlex.split(args.tallylock))
        return 0
    end = None if args.hours is None else time.monotonic() + args.hours * 3600
    work = args.work.resolve()
    if args.action == "smoke":
        import smoke
        return smoke.main(config, work, prepare(work, None), models)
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
