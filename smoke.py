"""The smoke test: every model answers 40 questions of each test with a few seeds, and the machine is measured.

The questions are not in the study. The results are for debugging and for one rule of PLAN.md: which models stay. Run it
with `python drive.py smoke`.
"""
from concurrent.futures import ThreadPoolExecutor
import heapq
import json
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
import urllib.request

import drive
import eval as study_eval

BUSY = 100              # requests in flight for a speed sample to count as busy
BINS = (1, 9, 17, 33, 65, 101)      # requests in flight, for the speed table
RUN_SECONDS = 1200      # one smoke run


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
                self.samples.append((time.monotonic(), drive.metric(text, "vllm:generation_tokens_total"),
                                     drive.metric(text, "vllm:num_requests_running"), drive.metric(text, "vllm:kv_cache_usage_perc"),
                                     drive.metric(text, "vllm:num_preemptions_total")))
            except OSError:
                pass
            time.sleep(0.5)

    def stop(self) -> dict:
        self.on = False
        self.thread.join()
        steps = [(b[0] - a[0], b[1] - a[1], min(a[2], b[2])) for a, b in zip(self.samples, self.samples[1:])]
        table = {}
        for low, high in zip(BINS, (*BINS[1:], 10**6)):
            mine = [step for step in steps if low <= step[2] < high and step[1] > 0]
            if mine:
                table[round(sum(step[2] for step in mine) / len(mine))] = round(sum(step[1] for step in mine) / sum(step[0] for step in mine))
        busy = [step for step in steps if step[2] >= BUSY]
        cut = lambda part: round(sum(step[1] for step in part) / sum(step[0] for step in part)) if part else None
        return {"speed": table, "tokens_a_second_busy": cut(busy), "busy_seconds": round(sum(step[0] for step in busy), 1),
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


def stays(config: dict, runs: dict) -> bool | None:
    """The rule of PLAN.md: a model stays when at most 20% of its answers to each test hit the length limit. None when a run failed."""
    if any("failed" in run for run in runs.values()):
        return None
    counts = {}
    for name, run in runs.items():
        test = name.split(".")[0]
        cut, answered = counts.get(test, (0, 0))
        counts[test] = cut + run["cut_off"], answered + run["answered"]
    return all(cut * 100 <= config["smoke"]["max_cut_off_percent"] * answered for cut, answered in counts.values())


def one_model(config: dict, work: Path, model: str, seeds: int, questions: dict, tests=None) -> dict:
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
            results = folder / f"{name}.results.jsonl"
            try:
                drive.step(f"eval.{name}", [sys.executable, "eval.py", "--test", plan["test"], "--model", model, "--arm", plan["arm"],
                           "--seed", seed, "--smoke", "--results", results, "--raw", folder / "raw"], RUN_SECONDS, work, cwd=drive.ROOT)
            except SystemExit as error:
                return name, {"failed": str(error)[-600:]}
            return name, summary(results, time.monotonic() - begun)

        jobs = [(plan, seed) for plan in drive.plans(config, [model]) if tests is None or plan["test"] in tests
                for seed in range(1, seeds + 1)]
        meter = Meter(server.url)
        with drive.Pulse(server.url, model, drive.BEAT), ThreadPoolExecutor(len(jobs)) as pool:      # all at once, so the server is as busy as in the study
            out["runs"] = dict(pool.map(one_run, jobs))
        out.update(meter.stop(), server_starts=server.starts, stays=stays(config, out["runs"]))
    lengths = {}
    for (plan, seed), run in zip(jobs, out["runs"].values()):
        if "failed" not in run:
            rows = study_eval.read_rows(folder / f"{plan['name']}.{seed}.results.jsonl")
            lengths.setdefault(plan["name"], []).extend(row["metadata"]["completion_tokens"] for row in rows if "pass" in row)
    out["study"] = estimate(config, model, out, questions, lengths)
    return out


def speed_at(table: dict, running: int) -> float:
    """Tokens a second with this many requests in flight, on straight lines between the measured points."""
    points = sorted((int(count), speed) for count, speed in table.items())
    if running <= points[0][0]:
        return points[0][1] * running / points[0][0]
    for (low, slow), (high, fast) in zip(points, points[1:]):
        if running <= high:
            return slow + (fast - slow) * (running - low) / (high - low)
    return points[-1][1]


def run_seconds(lengths: list, table: dict, in_flight: int) -> float:
    """How long one run takes: in_flight answers at a time, and at the end fewer and fewer. That slow end is why a run
    takes longer than its tokens at full speed."""
    waiting, clock, written = list(reversed(lengths)), 0.0, 0.0
    running = []        # for each answer in flight, how many tokens every stream has written when it ends
    while waiting or running:
        while waiting and len(running) < in_flight:
            heapq.heappush(running, written + waiting.pop())
        ends = heapq.heappop(running)
        clock += (ends - written) * (len(running) + 1) / speed_at(table, len(running) + 1)
        written = ends
    return clock


def estimate(config: dict, model: str, found: dict, questions: dict, lengths: dict) -> dict:
    """The least hours the study needs for one model on this machine, from the measured speeds and answer lengths, for the
    tests that were asked. It takes longer when 128 long answers do not fit into the server's cache at the same time.
    Empty when the smoke test was too small to load the server as the study does."""
    if max(map(int, found["speed"]), default=0) < BUSY or any("failed" in run for run in found["runs"].values()):
        return {}
    dice, tokens, seconds = random.Random(1), 0, found["start_seconds"]
    for plan in drive.plans(config, [model]):
        if plan["name"] not in lengths:
            continue
        drawn = dice.choices(lengths[plan["name"]], k=questions[plan["test"]])
        tokens += sum(drawn) * plan["runs"]
        seconds += run_seconds(drawn, found["speed"], config["request"]["in_flight"]) * plan["runs"]
    return {"million_tokens": round(tokens / 1e6, 1), "hours_at_least": round(seconds / 3600, 2)}


def main(config: dict, work: Path, facts: dict, models, seeds: int = 2, tests=None) -> int:
    (work / "smoke").mkdir(exist_ok=True)
    report, failed = {"machine": facts, "models": {}}, False
    questions = {name: len(study_eval.read_rows(drive.ROOT / test["file"])) for name, test in config["tests"].items()}
    for model in models or config["models"]:
        drive.say(f"smoke {model}")
        try:
            report["models"][model] = one_model(config, work, model, seeds, questions, tests)
        except (Exception, SystemExit) as error:
            report["models"][model], failed = {"error": f"{type(error).__name__}: {error}"}, True
        drive.write_json(work / "smoke" / "report.json", report)
        drive.say(json.dumps({model: {key: value for key, value in report["models"][model].items() if key != "runs"}}))
    return 1 if failed else 0
