"""The smoke test: every model answers 40 questions of each test with 2 seeds, and the machine is measured.

The questions are not in the study and the results are for debugging only. Run it with `python drive.py smoke`.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

import drive
import eval as study_eval

SEEDS = (1, 2)
BUSY = 100      # requests in flight for a speed sample to count


def metric(text: str, name: str) -> float | None:
    """The sum of one Prometheus metric over its labels."""
    found = re.findall(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? ([0-9.eE+-]+)$", text, re.M)
    return sum(map(float, found)) if found else None


class Meter:
    """Samples of the server's own counters, two a second."""

    def __init__(self, url: str):
        self.url, self.samples, self.on = url, [], True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self) -> None:
        while self.on:
            try:
                text = urllib.request.urlopen(f"{self.url}/metrics", timeout=5).read().decode()
                self.samples.append((time.monotonic(), metric(text, "vllm:generation_tokens_total"),
                                     metric(text, "vllm:num_requests_running"), metric(text, "vllm:kv_cache_usage_perc"),
                                     metric(text, "vllm:num_preemptions_total")))
            except OSError:
                pass
            time.sleep(0.5)

    def stop(self) -> dict:
        self.on = False
        self.thread.join()
        steps = [(b[0] - a[0], b[1] - a[1], min(a[2], b[2])) for a, b in zip(self.samples, self.samples[1:])]
        busy = [step for step in steps if step[2] >= BUSY]
        cut = lambda part: round(sum(step[1] for step in part) / sum(step[0] for step in part)) if part else None
        return {"tokens_a_second_busy": cut(busy), "busy_seconds": round(sum(step[0] for step in busy), 1),
                "tokens_a_second_all": cut(steps), "kv_cache_peak": max((s[3] or 0 for s in self.samples), default=None),
                "preemptions": self.samples[-1][4] if self.samples else None}


def longest_prompts(config: dict, model: str, url: str) -> dict:
    """The most prompt tokens of each study test, counted by the server's tokenizer. No answer is generated."""
    client, out = study_eval.Client(url, 120), {}
    for name, test in config["tests"].items():
        template = (drive.ROOT / test["prompt"]).read_text()
        bodies = [study_eval.request_body(config, name, model, "main", 1, template, row)
                  for row in study_eval.read_rows(drive.ROOT / test["file"])]
        with ThreadPoolExecutor(32) as pool:
            counts = list(pool.map(lambda body: client.post("/tokenize", {
                key: body[key] for key in ("model", "messages", "chat_template_kwargs")})["count"], bodies))
        out[name] = {"longest": max(counts), "mean": round(sum(counts) / len(counts)),
                     "fits": max(counts) + test["max_tokens"] <= config["server"]["max_model_len"]}
    return out


def summary(path: Path, seconds: float) -> dict:
    rows = study_eval.read_rows(path)
    answered = [row for row in rows if "pass" in row]
    return {"questions": len(rows), "answered": len(answered),
            "extracted": sum(row["metadata"]["extracted"] is not None for row in answered),
            "cut_off": sum(row["metadata"]["finish"] == "length" for row in answered),
            "passed": sum(row["pass"] for row in answered),
            "tokens": sum(row["metadata"]["completion_tokens"] for row in answered), "seconds": round(seconds, 1)}


def one_model(config: dict, work: Path, model: str) -> dict:
    out, folder = {"runs": {}}, work / "smoke"
    started = time.monotonic()
    with drive.Server(model, work) as server:
        out["start_seconds"] = round(time.monotonic() - started)
        out["gpu_memory_used_mib"] = int(drive.shell(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]))
        out["prompts"] = longest_prompts(config, model, server.url)

        def one_run(job):
            plan, seed = job
            name = f"{plan['name']}.{seed}"
            begun = time.monotonic()
            done = subprocess.run([sys.executable, "eval.py", "--test", plan["test"], "--model", model, "--arm", plan["arm"],
                                   "--seed", str(seed), "--smoke", "--results", str(folder / f"{name}.results.jsonl"),
                                   "--raw", str(folder / "raw")], cwd=drive.ROOT, text=True, capture_output=True)
            (work / "logs" / f"eval.{name}.log").write_text(done.stdout + done.stderr)
            return name, summary(folder / f"{name}.results.jsonl", time.monotonic() - begun) if done.returncode == 0 else {
                "failed": done.stderr[-300:]}

        jobs = [(plan, seed) for plan in drive.plans(config, [model]) for seed in SEEDS]
        meter = Meter(server.url)
        with ThreadPoolExecutor(len(jobs)) as pool:      # all at once, so the server is as busy as in the study
            out["runs"] = dict(pool.map(one_run, jobs))
        out.update(meter.stop(), server_starts=server.starts)
    return out


def estimate(config: dict, model: str, found: dict, questions: dict) -> dict:
    """Hours the study needs for one model on this machine: its mean answer length times every answer, at the busy speed."""
    speed, tokens = found["tokens_a_second_busy"], 0
    if not speed or any("failed" in run for run in found["runs"].values()):
        return {}
    for plan in drive.plans(config, [model]):
        mine = [found["runs"][f"{plan['name']}.{seed}"] for seed in SEEDS]
        mean = sum(run["tokens"] for run in mine) / sum(run["answered"] for run in mine)
        tokens += mean * questions[plan["test"]] * plan["runs"]
    return {"million_tokens": round(tokens / 1e6, 1), "hours": round((tokens / speed + found["start_seconds"]) / 3600, 2)}


def main(config: dict, work: Path, facts: dict, models) -> int:
    (work / "smoke").mkdir(exist_ok=True)
    report, failed = {"machine": facts, "models": {}}, False
    questions = {name: len(study_eval.read_rows(drive.ROOT / test["file"])) for name, test in config["tests"].items()}
    for model in models or config["models"]:
        drive.say(f"smoke {model}")
        try:
            found = report["models"][model] = one_model(config, work, model)
            found["study"] = estimate(config, model, found, questions)
        except (Exception, SystemExit) as error:
            report["models"][model], failed = {"error": f"{type(error).__name__}: {error}"}, True
        drive.write_json(work / "smoke" / "report.json", report)
        drive.say(json.dumps({model: {key: value for key, value in report["models"][model].items() if key != "runs"}}))
    return 1 if failed else 0
