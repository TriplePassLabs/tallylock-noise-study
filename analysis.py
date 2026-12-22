"""Every table and figure of the study, from the receipt files alone.

    python analysis.py RECEIPTS_FOLDER --out FOLDER [--jobs 4] [--no-figures]

Needs TallyLock (it checks every receipt file first and supplies the release rules) and, for the figures only,
matplotlib. The same receipt files always give the same tables. The definitions are those of PLAN.md.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from math import comb, sqrt
from pathlib import Path
import random

import tallylock_adapter as adapter

BEST_OF = (2, 3, 5, 10)
GROUPS = (1, 3, 5, 10)
DRAWS = 1000
STATES = ("worse", "unclear", "runs_disagree", "unknown", "not_worse")
SHOWN = {"worse": "says worse", "unclear": "unclear", "runs_disagree": "runs disagree", "unknown": "too few runs"}


# One set of scores. Everything is an exact fraction until it is shown.

def mean(values: list) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def deviation(values: list) -> float:
    """The sample standard deviation, with n - 1."""
    middle = mean(values)
    return sqrt(sum((value - middle) ** 2 for value in values) / (len(values) - 1))


def gaps(values: list) -> list:
    """The gap of every pair of runs, smallest first."""
    return sorted(abs(a - b) for index, a in enumerate(values) for b in values[index + 1:])


def percentile(ordered: list, percent: int):
    """Nearest rank: the smallest value with at least this percent of all values at or below it."""
    return ordered[-(-percent * len(ordered) // 100) - 1]


def spread(scores: list) -> dict:
    pairs = gaps(scores)
    return {"runs": len(scores), "mean": mean(scores), "sd": deviation(scores), "lowest": min(scores), "highest": max(scores),
            "range": max(scores) - min(scores), "mean_gap": mean(pairs), "gap_95": percentile(pairs, 95)}


def best_of(scores: list, count: int) -> Fraction:
    """The expected maximum of count runs drawn without replacement, minus the mean of all runs.

    The k-th lowest score is the maximum of a draw when the other count - 1 runs come from the k - 1 below it."""
    ordered = sorted(scores)
    ways = sum(comb(index, count - 1) * score for index, score in enumerate(ordered))
    return Fraction(ways) / comb(len(ordered), count) - mean(scores)


# Two models.

def wrong_order(left: list, right: list) -> Fraction:
    """The share of one-run-each pairings whose order is not the order of the means; a tie counts as half."""
    sign = (mean(left) > mean(right)) - (mean(left) < mean(right))
    if sign == 0:
        raise ValueError("the means are equal, so there is no order to compare with")
    twice = sum(1 if a == b else 2 * (((a > b) - (a < b)) != sign) for a in left for b in right)
    return Fraction(twice, 2 * len(left) * len(right))


def ranking(plans: list) -> list:
    """Every pair of models of one test, the higher mean first."""
    ordered, rows = sorted(plans, key=lambda plan: (-mean(plan.scores), plan.model)), []
    for index, high in enumerate(ordered):
        for low in ordered[index + 1:]:
            same = mean(high.scores) == mean(low.scores)
            rows.append({"test": high.test, "higher": high.model, "lower": low.model, "gap": mean(high.scores) - mean(low.scores),
                         "clearly_apart": adapter.apart(high.scores, low.scores),
                         "wrong": None if same else wrong_order(high.scores, low.scores)})
    return rows


def next_weaker(plan, plans: list):
    """The model with the highest mean among those that are lower and clearly apart, or None."""
    below = [other for other in plans if mean(other.scores) < mean(plan.scores) and adapter.apart(plan.scores, other.scores)]
    return max(below, key=lambda other: (mean(other.scores), other.model), default=None)


# The release rules.

def draws(kind: str, base, cand, size: int, count: int):
    """count seeded draws of a baseline and a candidate group. With nothing changed both come from the same runs and
    share none."""
    dice = random.Random(f"{kind}|{base.name}|{cand.name}|{size}")
    for _ in range(count):
        if kind == "same":
            picked = dice.sample(range(len(base.runs)), 2 * size)
            left, right = picked[:size], picked[size:]
        else:
            left, right = dice.sample(range(len(base.runs)), size), dice.sample(range(len(cand.runs)), size)
        yield [base.runs[index] for index in left], [cand.runs[index] for index in right]


def gate_row(job) -> dict:
    """How often each rule gives each state, for one model, group size and kind of change."""
    kind, base, cand, size, count = job
    row = {"kind": kind, "test": base.test, "baseline": base.model, "candidate": cand.model, "size": size, "draws": count}
    needed = 2 * size if kind == "same" else size
    if min(len(base.runs), len(cand.runs)) < needed:
        return {**row, **{rule: None for rule in adapter.RULES}}
    states = {rule: [] for rule in adapter.RULES}
    for left, right in draws(kind, base, cand, size, count):
        for rule in adapter.RULES:
            states[rule].append(adapter.verdict(rule, left, right, base.cases))
    return {**row, **{rule: {state: found.count(state) for state in STATES} for rule, found in states.items()}}


def gate_jobs(plans: list, count: int) -> list:
    jobs = []
    for plan in plans:
        jobs += [("same", plan, plan, size, count) for size in GROUPS]
        weaker = next_weaker(plan, [other for other in plans if other.test == plan.test])
        if weaker is not None:
            jobs += [("weaker", plan, weaker, size, count) for size in GROUPS]
    return jobs


# All of it.

def read(folder: Path) -> list:
    """Every receipt file of the folder, checked, from one commit, with one lock a test and one kind of server a model."""
    plans = [adapter.load(path) for path in sorted(folder.glob("*.tallylock.json"))]
    if not plans:
        raise SystemExit(f"no receipt files (*.tallylock.json) in {folder}")
    for what, found in (("commit", {plan.commit for plan in plans}), *(
            (f"{test} lock", {plan.lock for plan in plans if plan.test == test}) for test in {plan.test for plan in plans}), *(
            (f"server of {model}", {plan.server for plan in plans if plan.model == model}) for model in {plan.model for plan in plans})):
        if len(found) != 1:
            raise SystemExit(f"the receipt files have more than one {what}")
    if len({plan.name for plan in plans}) != len(plans):
        raise SystemExit("two receipt files hold the same test, model and arm")
    return plans


def analyse(plans: list, count: int = DRAWS, workers: int = 1) -> dict:
    main = [plan for plan in plans if plan.arm == "main"]
    jobs = gate_jobs(main, count)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            gates = list(pool.map(gate_row, jobs))
    else:
        gates = [gate_row(job) for job in jobs]
    tests = sorted({plan.test for plan in main})
    return {"plans": [{"test": plan.test, "model": plan.model, "arm": plan.arm, "cases": len(plan.cases),
                       "recorded": plan.recorded, "completed": len(plan.runs), "claim": plan.claim, "server": plan.server} for plan in plans],
            "spread": [{"test": plan.test, "model": plan.model, "arm": plan.arm, **spread(plan.scores)} for plan in plans],
            "best_of": [{"test": plan.test, "model": plan.model, "arm": plan.arm,
                         **{str(n): best_of(plan.scores, n) if n <= len(plan.scores) else None for n in BEST_OF}} for plan in plans],
            "ranking": [row for test in tests for row in ranking([plan for plan in main if plan.test == test])],
            "gates": gates}


def pooled(gates: list, kind: str, size: int, rule: str, state: str = "worse") -> Fraction | None:
    """The mean share over all models and tests."""
    found = [Fraction(row[rule][state], row["draws"]) for row in gates
             if row["kind"] == kind and row["size"] == size and row[rule] is not None]
    return mean(found) if found else None


def points(value, places: int = 2) -> str:
    """A share as percent, or percentage points."""
    return "-" if value is None else f"{float(value) * 100:.{places}f}"


def table(head: list, rows: list) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines) + "\n"


def markdown(result: dict) -> str:
    parts = ["# Tables of the noise study\n\nMade by analysis.py from the receipt files. Scores and gaps are in percent and percentage points.\n"]
    parts.append("## Runs\n\n" + table(["Test", "Model", "Arm", "Questions", "Recorded", "Completed"], [
        [row[key] for key in ("test", "model", "arm", "cases", "recorded", "completed")] for row in result["plans"]]))
    parts.append(table(["Model", "Server"], sorted({(row["model"], row["server"]) for row in result["plans"]})))
    parts.append("## 1. Spread\n\nGap: the difference of two runs, over all pairs.\n\n" + table(
        ["Test", "Model", "Arm", "Runs", "Mean", "SD", "Lowest", "Highest", "Range", "Mean gap", "95% of gaps at most"],
        [[row["test"], row["model"], row["arm"], row["runs"], *(points(row[key]) for key in (
            "mean", "sd", "lowest", "highest", "range", "mean_gap", "gap_95"))] for row in result["spread"]]))
    parts.append("## 2. Best of N\n\nPoints that the best of N runs adds to the mean.\n\n" + table(
        ["Test", "Model", "Arm", *(f"N = {n}" for n in BEST_OF)],
        [[row["test"], row["model"], row["arm"], *(points(row[str(n)]) for n in BEST_OF)] for row in result["best_of"]]))
    for apart, title in ((True, "Pairs that are clearly apart"), (False, "Pairs that are not clearly apart, so the right order is not known")):
        rows = [[row["test"], row["higher"], row["lower"], points(row["gap"]), points(row["wrong"], 1)]
                for row in result["ranking"] if row["clearly_apart"] is apart]
        parts.append(f"## 3. Ranking: {title[0].lower() + title[1:]}\n\n" + (table(
            ["Test", "Higher mean", "Lower mean", "Gap of means", "Single runs in the other order, %"], rows) if rows else "None.\n"))
    for kind, title in (("same", "nothing changed"), ("weaker", "the next weaker model")):
        rows = [row for row in result["gates"] if row["kind"] == kind]
        shares = lambda row: [cell for rule in adapter.RULES for cell in (
            ["-"] * len(SHOWN) if row[rule] is None else [points(Fraction(row[rule][state], row["draws"]), 1) for state in SHOWN])]
        body = [[row["test"], row["baseline"], *([row["candidate"]] if kind == "weaker" else []), row["size"], *shares(row)] for row in rows]
        body += [["all", "mean", *([""] if kind == "weaker" else []), size, *(points(pooled(rows, kind, size, rule, state), 1)
                  for rule in adapter.RULES for state in SHOWN)] for size in GROUPS]
        parts.append(f"## 4. Gates: {title}\n\nShare of draws in percent. Says worse: the release is blocked. Too few runs: the rule will not judge, which\nalso blocks unless the team allows it. Unclear and runs disagree: a warning, not a block. The exact rule knows only\nworse and not worse.\n\n" + table(
            ["Test", "Baseline", *(["Candidate"] if kind == "weaker" else []), "Runs a side",
             *(f"{rule}: {name}" for rule in adapter.RULES for name in SHOWN.values())], body))
    return "\n".join(parts)


def plain(value):
    """Fractions as text, so the JSON file is exact."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [plain(item) for item in value]
    return str(value) if isinstance(value, Fraction) else value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    plans = read(args.receipts)
    result = analyse(plans, workers=args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.json").write_text(json.dumps(plain(result), indent=1) + "\n")
    (args.out / "tables.md").write_text(markdown(result))
    if not args.no_figures:
        import figures
        figures.draw(plans, result, args.out)
    print(f"{len(plans)} receipt files read; tables in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
