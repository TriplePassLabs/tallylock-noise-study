"""Write the answer part of README.md from the tables of analysis.py, so that no result in it is typed by hand.

    python report.py RESULTS README.md --receipts RECEIPTS     write the part between the two report lines, and its pictures
    python report.py RESULTS README.md --check                 change nothing; exit 1 when README.md says something else

RESULTS is the folder that analysis.py filled. Every sentence has a form for each outcome that PLAN.md allows, also for
"no effect" and for results that speak against TallyLock's rule. All forms were written while the runs were still under
way, before anybody had seen a score.
"""
import argparse
from dataclasses import replace
import difflib
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import tempfile

import analysis

BEGIN, END = "<!-- report.py writes from here -->\n", "<!-- report.py writes to here -->\n"
SIDE = 5                         # runs of each version in the sentence about release checks; the table shows the others too
ANSWERS = (("Simple check: blocks", "exact", ("worse",)), ("TallyLock: worse", "noise", ("worse",)),
           ("TallyLock: warns", "noise", ("unclear", "runs_disagree")), ("TallyLock: more runs needed", "noise", ("unknown",)),
           ("TallyLock: not worse", "noise", ("not_worse",)))
LIMIT = Fraction(35, 1000)       # what TallyLock's rule allows itself for calling an unchanged version worse (PLAN.md)
MODELS = {"qwen3-4b-2507": "Qwen3-4B", "phi-4-mini": "Phi-4-mini", "smollm3-3b": "SmolLM3-3B", "qwen3-1.7b": "Qwen3-1.7B",
          "olmo-2-1b": "OLMo 2 1B"}
TESTS = {"gsm8k": "GSM8K", "mmlu_pro": "MMLU-Pro"}


# Numbers and names as text.

def number(value) -> str:
    """Percent or points with one decimal. A small value never looks like none, and a large share never like all."""
    shown = float(value) * 100
    if value == int(value):
        return f"{shown:.0f}"
    if abs(shown) < 0.05:
        return "less than 0.1"
    return "more than 99.9" if 99.95 <= shown < 100 else f"{shown:.1f}"


def between(values: list) -> str:
    """The lowest and the highest of some values, in as few words as they need."""
    low, high = min(values), max(values)
    if number(low) == number(high) or float(high) < 0.0005:
        return number(high)
    return f"up to {number(high)}" if float(low) < 0.0005 else f"{number(low)} to {number(high)}"


def name(row: dict, key: str = "model") -> str:
    return f"{MODELS.get(row[key], row[key])} on {TESTS.get(row['test'], row['test'])}"


def main_rows(result: dict, table: str) -> list:
    return [row for row in result[table] if row["arm"] == "main"]


def share(result: dict, kind: str, size: int, rule: str, *answers) -> Fraction | None:
    """How often one check gives one of these answers, the mean over models and tests. None when no model has enough runs."""
    found = [analysis.pooled(result["gates"], kind, size, rule, answer) for answer in answers]
    return None if None in found else sum(found)


# The five sentences, in the order of the questions in PLAN.md.

def spread_sentence(result: dict) -> str:
    gaps = [Fraction(row["mean_gap"]) for row in main_rows(result, "spread")]
    if not any(gaps):
        return "Nothing moved: every run of a model on the same test gave the same score."
    return f"Two runs of the same model on the same test were {between(gaps)} points apart on average, although nothing had changed."


def cold_sentence(result: dict) -> str:
    """Temperature 0, which many people expect to end the noise."""
    cold = [Fraction(row["mean_gap"]) for row in result["spread"] if row["arm"] == "greedy"]
    warm = [Fraction(row["mean_gap"]) for row in main_rows(result, "spread") if row["test"] == "gsm8k"]
    moved = [gap for gap in cold if gap]
    if not moved:
        return "At temperature 0 the noise was gone: every model gave the same GSM8K score in every run."
    usual = f"at temperature 0.7 it was {between(warm)}"
    if len(moved) == len(cold):
        return ("At temperature 0, which many people expect to give the same answers every time, two GSM8K runs of a model were still "
                f"{between(moved)} points apart on average ({usual}).")
    others = "For the other one, two runs" if len(moved) == 1 else "For the others, two runs"
    return (f"At temperature 0 the GSM8K score of {len(cold) - len(moved)} of the {len(cold)} models was the same in every run. "
            f"{others} were {between(moved)} points apart on average ({usual}).")


def best_sentence(result: dict) -> str:
    gains = [Fraction(row["5"]) for row in main_rows(result, "best_of") if row["5"] is not None]
    if not gains:
        return "Too few runs were completed to say what picking the best of five adds."
    if not any(gains):
        return "Reporting the best of five runs added nothing, because the scores did not differ."
    return f"Whoever reports the best of five runs instead of the average gets {between(gains)} points more, from luck alone."


def ranking_sentence(result: dict) -> str:
    pairs, tests = result["ranking"], len({row["test"] for row in result["ranking"]})
    apart = [row for row in pairs if row["clearly_apart"]]
    many = f"{len(pairs)} pairs of models" + (f" ({len(pairs) // tests} on each test)" if tests > 1 else "")
    if not apart:
        return (f"None of the {many} was clearly apart, even with all runs together, so this study cannot say how often one run shows the "
                "wrong order.")
    worst, close = max(apart, key=lambda row: Fraction(row["wrong"])), len(pairs) - len(apart)
    if Fraction(worst["wrong"]):
        much = number(Fraction(worst["wrong"]))
        order = (f"Even when two models were clearly apart, one run of each showed the wrong order in {'' if much.startswith('less') else 'up to '}{much}% "
                 f"of the cases ({MODELS.get(worst['higher'], worst['higher'])} against {name(worst, 'lower')}).")
    else:
        order = "When two models were clearly apart, one run of each always showed the right order."
    if not close:
        return f"{order} With all runs together, all {many} were clearly apart."
    return f"{order} {close} of the {many} {'was' if close == 1 else 'were'} too close to call, even with all runs together."


def caught(who: str, value: Fraction) -> str:
    if value in (0, 1):
        return f"{who} caught it every time" if value else f"{who} never caught it"
    return f"{who} caught it {'only ' if value < Fraction(1, 2) else ''}in {number(value)}% of the cases"


def release_sentence(result: dict) -> str:
    """What each check does when nothing changed, and when a weaker model came in."""
    simple, rule = share(result, "same", SIDE, "exact", "worse"), share(result, "same", SIDE, "noise", "worse")
    if simple is None or rule is None:
        return "Too few runs were completed to try the release checks with five runs of each version."
    text = (f"With five runs of each version, a check that blocks on any lower score stopped {number(simple) + '%' if simple else 'none'} of the releases in which "
            "nothing had changed.")
    says = f"called {number(rule)}% of them worse" if rule else "called none of them worse"
    if rule > LIMIT:
        says += f", which is more than the {number(LIMIT)}% it allows itself"
    text += f" TallyLock's rule was no better: it {says}." if rule and rule >= simple else f" TallyLock's rule {says}."
    warned, short = share(result, "same", SIDE, "noise", "unclear", "runs_disagree"), share(result, "same", SIDE, "noise", "unknown")
    if warned:
        text += f" In {number(warned)}% it only warned that it cannot tell."
    if short:
        text += f" In {number(short)}% it stopped the release and asked for more runs."
    found, plain = share(result, "weaker", SIDE, "noise", "worse"), share(result, "weaker", SIDE, "exact", "worse")
    if found is None:
        return f"{text} No model had a clearly weaker one below it, so this study cannot say how often a real loss is caught."
    if found == plain:
        both = caught("both checks", found) if found else "neither check caught it"
    else:
        both = f"{caught('the rule', found)}, and {caught('the simple check', plain)}"
    return f"{text} When the next weaker model took a model's place, {both}."


def sentences(result: dict) -> list:
    return [sentence(result) for sentence in (spread_sentence, cold_sentence, best_sentence, ranking_sentence, release_sentence)]


# The pictures, the table and the lines below it.

def picture(result: dict, test: str) -> str:
    """The picture of one test. Its text for people who cannot see it holds the numbers."""
    rows = sorted((row for row in main_rows(result, "spread") if row["test"] == test), key=lambda row: -Fraction(row["mean"]))
    scores = "; ".join(f"{MODELS.get(row['model'], row['model'])} {number(Fraction(row['lowest']))} to {number(Fraction(row['highest']))}" for row in rows)
    return (f'<img src="results/runs-{test}.png" width="410" alt="Every run on {TESTS.get(test, test)} as a dot. '
            f'Lowest to highest score at temperature 0.7, in percent: {scores}.">')


def caption(result: dict) -> str:
    widest = max(main_rows(result, "spread"), key=lambda row: Fraction(row["range"]))
    if not Fraction(widest["range"]):
        return "Every dot is one run, and all runs of a model lie on top of each other."
    return (f"Every dot is one run of the whole test. The widest row is {name(widest)}: its lowest and its highest run at temperature 0.7 are "
            f"{number(Fraction(widest['range']))} points apart.")


def release_table(result: dict) -> str:
    """Both checks on both kinds of release, in percent. Five narrow columns, so that all of it fits on a phone."""
    rows = []
    for kind, title in (("same", "**Nothing changed**"), ("weaker", "**The next weaker model**")):
        if not any(row["kind"] == kind for row in result["gates"]):
            continue
        rows.append([title, *[""] * len(analysis.GROUPS)])
        for label, rule, answers in ANSWERS:
            found = [share(result, kind, size, rule, *answers) for size in analysis.GROUPS]
            rows.append([label, *("-" if value is None else number(value).replace("less than ", "&lt;").replace("more than ", "&gt;") for value in found)])
    head, _, *lines = analysis.table(["Runs of each version", *analysis.GROUPS], rows).splitlines()
    return "\n".join([head, "| --- |" + " ---: |" * len(analysis.GROUPS), *lines]) + "\n"


def left_out(result: dict) -> str:
    """Two groups of 10 need 20 completed runs, and a model with a failed run does not have them."""
    same = [row for row in result["gates"] if row["kind"] == "same"]
    short = {size: sum(row["size"] == size and row["noise"] is None for row in same) for size in analysis.GROUPS}
    return "".join(f" The column for {size} leaves out {count} of the {sum(row['size'] == size for row in same)} pairings of a model and a test: failed runs left "
                   "too few there." for size, count in short.items() if count)


def limit_note(result: dict) -> str:
    """How each model, test and number of runs stands against the rule's own limit; the table shows only the mean."""
    found = [(Fraction(row["noise"]["worse"], row["draws"]), row) for row in result["gates"]
             if row["kind"] == "same" and row["size"] > 1 and row["noise"] is not None]
    if not found:
        return ""
    top, row = max(found, key=lambda item: item[0])
    over = sum(share > LIMIT for share, _ in found)
    where = f"{name(row, 'baseline')}, {row['size']} runs of each version"
    first = f"TallyLock's rule allows itself to call an unchanged version worse in {number(LIMIT)}% of the cases. The table shows means."
    if not over:
        return f"{first} Taken one by one, all {len(found)} results behind them are within that limit too; the highest is {number(top)}% ({where})."
    many = f"all {over} results behind them are" if over == len(found) else f"{over} of the {len(found)} results behind them {'is' if over == 1 else 'are'}"
    return f"{first} Taken one by one, {many} above that limit, the highest with {number(top)}% ({where})."


def swap_note(result: dict) -> str:
    gaps = {(row["test"], row["higher"], row["lower"]): Fraction(row["gap"]) for row in result["ranking"]}
    swaps = sorted({(row["test"], row["baseline"], row["candidate"]) for row in result["gates"] if row["kind"] == "weaker"})
    if not swaps:
        return "No model had a clearly weaker one below it on the same test, so there was no real loss to look for."
    sizes = [gaps[swap] for swap in swaps]
    return (f"The {len(swaps)} swaps to the next weaker model cost {between(sizes)} points. A smaller loss is harder to find."
            if len(swaps) > 1 else f"The one swap to a weaker model cost {between(sizes)} points. A smaller loss is harder to find.")


def runs_note(result: dict) -> str:
    recorded, completed = (sum(row[key] for row in result["plans"]) for key in ("recorded", "completed"))
    failed = recorded - completed
    counted = (f"All {recorded} runs were completed." if not failed else
               f"{recorded} runs were made, and {failed} of them failed. The failed {'one stays' if failed == 1 else 'ones stay'} in the record, "
               f"{'has' if failed == 1 else 'have'} no score and {'was' if failed == 1 else 'were'} not repeated.")
    kinds = {}
    for row in result["plans"]:
        found = re.search(r"on one (.+?)\. Number format", row["server"])
        kinds.setdefault(found[1] if found else "a GPU that is not named", set()).add(MODELS.get(row["model"], row["model"]))
    if len(kinds) == 1:
        return f"{counted} Every model ran on one {next(iter(kinds))}."
    return f"{counted} " + " ".join(f"{', '.join(sorted(models))} ran on one {kind}." for kind, models in sorted(kinds.items()))


def block(result: dict) -> str:
    """Everything between the two report lines."""
    tests = sorted({row["test"] for row in main_rows(result, "spread")})
    draws = max((row["draws"] for row in result["gates"]), default=0)
    lines = "\n".join(f"{index}. {sentence}" for index, sentence in enumerate(sentences(result), 1))
    pictures = "\n".join(picture(result, test) for test in tests)
    return f"""## The answer

{lines}

A point is one question in a hundred. The temperature sets how freely a model picks its next word; at 0 it takes the likeliest one.
{runs_note(result)}

{pictures}

*{caption(result)}*

How often each check gives each answer, in percent:

{release_table(result)}
The simple check blocks when the mean or the worst run is lower at all. TallyLock's "worse" and "more runs needed" block a release too.
It warns, and blocks nothing, when it cannot tell or when the runs of one side disagree. Each number is a mean over models and tests, from {draws:,} random draws of two groups of runs for each.{left_out(result)}

{limit_note(result)}
{swap_note(result)} [results/tables.md](results/tables.md) has every model and test on its own.

"""


def draw(receipts: Path, results: Path) -> None:
    """The two pictures of README.md: figures.py draws one test at a time, so a phone can show them below each other."""
    import figures
    plans = analysis.read(receipts)
    for test in sorted({plan.test for plan in plans}):
        with tempfile.TemporaryDirectory() as folder:
            figures.runs([replace(plan, model=MODELS.get(plan.model, plan.model)) for plan in plans if plan.test == test], Path(folder))
            for path in Path(folder).iterdir():
                shutil.copyfile(path, results / f"runs-{test}{path.suffix}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("readme", type=Path)
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    new = block(json.loads((args.results / "tables.json").read_text()))
    text = args.readme.read_text()
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise SystemExit(f"{args.readme} does not have the two report lines")
    before, rest = text.split(BEGIN)
    old, after = rest.split(END)
    if args.check:
        print("\n".join(difflib.unified_diff(old.splitlines(), new.splitlines(), str(args.readme), "report.py", lineterm="")) or
              f"{args.readme} says what the tables say")
        return int(old != new)
    args.readme.write_text(before + BEGIN + new + END + after)
    if args.receipts:
        draw(args.receipts, args.results)
    print(f"wrote the answer part of {args.readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
