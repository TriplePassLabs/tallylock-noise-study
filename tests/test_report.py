"""Every sentence of the answer part of README.md, for every outcome that PLAN.md allows, on made-up tables."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import random
import re

import pytest

pytest.importorskip("tallylock")
import analysis
import report
import tallylock_adapter as adapter

F = Fraction
FIVE = list(report.MODELS)


def spread(model="olmo-2-1b", test="gsm8k", arm="main", gap=F(1, 100), wide=F(3, 100), runs=20):
    return {"test": test, "model": model, "arm": arm, "runs": runs, "mean": F(1, 2), "sd": 0.01, "lowest": F(1, 2) - wide / 2,
            "highest": F(1, 2) + wide / 2, "range": wide, "mean_gap": gap, "gap_95": gap * 2}


def best(gain, model="olmo-2-1b", test="gsm8k"):
    return {"test": test, "model": model, "arm": "main", "2": gain, "3": gain, "5": gain, "10": gain}


def pair(wrong, clear=True, higher="qwen3-4b-2507", lower="olmo-2-1b", test="gsm8k", gap=F(5, 100)):
    return {"test": test, "higher": higher, "lower": lower, "gap": gap, "clearly_apart": clear, "wrong": wrong}


def gate(kind, simple, rule, size=5, model="qwen3-4b-2507", other=None, warns=0, disagree=0, short=0, test="gsm8k"):
    states = lambda worse, warns=0, disagree=0, short=0: {"worse": worse, "unclear": warns, "runs_disagree": disagree, "unknown": short,
                                                          "not_worse": 1000 - worse - warns - disagree - short}
    return {"kind": kind, "test": test, "baseline": model, "candidate": other or model, "size": size, "draws": 1000,
            "exact": None if simple is None else states(simple), "noise": None if rule is None else states(rule, warns, disagree, short)}


def tables(**more):
    """The tables of a made-up study in which everything is ordinary."""
    plan = lambda test, model, arm, runs: {"test": test, "model": model, "arm": arm, "cases": 1000, "recorded": runs, "completed": runs, "claim": None,
                                           "server": "Server: vllm 1, on one NVIDIA L4. Number format bfloat16."}
    result = {"plans": [plan(test, model, arm, runs) for model in FIVE for test, arm, runs in (
                  ("gsm8k", "main", 20), ("mmlu_pro", "main", 20), ("gsm8k", "greedy", 10))],
              "spread": [spread(model, test, arm, gap) for model in FIVE for test, arm, gap in (
                  ("gsm8k", "main", F(8, 1000)), ("mmlu_pro", "main", F(12, 1000)), ("gsm8k", "greedy", F(2, 1000)))],
              "best_of": [best(F(9, 1000)), best(F(15, 1000), test="mmlu_pro")],
              "ranking": [pair(F(0)), pair(F(1, 8), higher="phi-4-mini", lower="smollm3-3b"), pair(F(2, 5), clear=False)],
              "gates": [gate(kind, simple, rule, size, other=None if kind == "same" else "olmo-2-1b", warns=warns) for size in analysis.GROUPS
                        for kind, simple, rule, warns in (("same", 660, 14, 470), ("weaker", 999, 991, 9))]}
    return {**result, **more}


def test_the_ordinary_outcome_word_for_word():
    assert report.sentences(tables()) == [
        "Two runs of the same model on the same test were 0.8 to 1.2 points apart on average, although nothing had changed.",
        "At temperature 0, which many people expect to give the same answers every time, two GSM8K runs of a model were still 0.2 points "
        "apart on average (at temperature 0.7 it was 0.8).",
        "Whoever reports the best of five runs instead of the average gets 0.9 to 1.5 points more, from luck alone.",
        "Even when two models were clearly apart, one run of each showed the wrong order in up to 12.5% of the cases (Phi-4-mini against "
        "SmolLM3-3B on GSM8K). 1 of the 3 pairs of models was too close to call, even with all runs together.",
        "With five runs of each version, a check that blocks on any lower score stopped 66.0% of the releases in which nothing had changed. "
        "TallyLock's rule called 1.4% of them worse. In 47.0% it only warned that it cannot tell. When the next weaker model took a model's "
        "place, the rule caught it in 99.1% of the cases, and the simple check caught it in 99.9% of the cases."]


def test_no_noise_at_all():
    still = [spread(model, test, arm, F(0), F(0)) for model in FIVE for test, arm in (("gsm8k", "main"), ("mmlu_pro", "main"), ("gsm8k", "greedy"))]
    result = tables(spread=still, best_of=[best(F(0))], ranking=[pair(F(0))] * 3, gates=[gate("same", 0, 0), gate("weaker", 1000, 1000, other="olmo-2-1b")])
    assert report.sentences(result) == [
        "Nothing moved: every run of a model on the same test gave the same score.",
        "At temperature 0 the noise was gone: every model gave the same GSM8K score in every run.",
        "Reporting the best of five runs added nothing, because the scores did not differ.",
        "When two models were clearly apart, one run of each always showed the right order. With all runs together, all 3 pairs of models were "
        "clearly apart.",
        "With five runs of each version, a check that blocks on any lower score stopped none of the releases in which nothing had changed. TallyLock's "
        "rule called none of them worse. When the next weaker model took a model's place, both checks caught it every time."]
    assert report.caption(result) == "Every dot is one run, and all runs of a model lie on top of each other."


@pytest.mark.parametrize("still, text", [
    (1, "At temperature 0 the GSM8K score of 1 of the 5 models was the same in every run. For the others, two runs were 0.2 points apart"),
    (4, "At temperature 0 the GSM8K score of 4 of the 5 models was the same in every run. For the other one, two runs were 0.2 points apart")])
def test_some_models_are_steady_at_temperature_0(still, text):
    rows = [row for row in tables()["spread"] if row["arm"] == "main"]
    rows += [spread(model, arm="greedy", gap=F(0) if index < still else F(2, 1000)) for index, model in enumerate(FIVE)]
    assert report.cold_sentence(tables(spread=rows)).startswith(text)


def test_ranking_outcomes():
    say = lambda *pairs: report.ranking_sentence(tables(ranking=list(pairs)))
    close = pair(F(2, 5), clear=False)
    assert say(close, close) == ("None of the 2 pairs of models was clearly apart, even with all runs together, so this study cannot say how often one run "
                                 "shows the wrong order.")
    assert say(pair(F(0)), close, close).endswith("always showed the right order. 2 of the 3 pairs of models were too close to call, even with all runs together.")
    assert say(pair(F(1, 4000)), pair(F(0)), pair(F(0), test="mmlu_pro"), pair(F(0), test="mmlu_pro")) == (
        "Even when two models were clearly apart, one run of each showed the wrong order in less than 0.1% of the cases (Qwen3-4B against OLMo 2 1B on "
        "GSM8K). With all runs together, all 4 pairs of models (2 on each test) were clearly apart.")


@pytest.mark.parametrize("same, swap, text", [
    ((600, 0), (1000, 1000), " TallyLock's rule called none of them worse. When the next weaker model took a model's place, both checks caught it every time."),
    ((600, 35), (990, 500), " TallyLock's rule called 3.5% of them worse. When the next weaker model took a model's place, the rule caught it in 50.0% of the cases, "
                            "and the simple check caught it in 99.0% of the cases."),
    ((600, 36), (990, 700), " TallyLock's rule called 3.6% of them worse, which is more than the 3.5% it allows itself. When"),
    ((600, 20), (1000, 499), "the rule caught it only in 49.9% of the cases, and the simple check caught it every time."),
    ((600, 20), (990, 0), "the rule never caught it, and the simple check caught it in 99.0% of the cases."),
    ((600, 20), (0, 0), "When the next weaker model took a model's place, neither check caught it."),
    ((600, 20), (90, 90), "When the next weaker model took a model's place, both checks caught it only in 9.0% of the cases."),
    ((20, 20), (990, 900), " TallyLock's rule was no better: it called 2.0% of them worse. When"),
    ((20, 60), (100, 90), " TallyLock's rule was no better: it called 6.0% of them worse, which is more than the 3.5% it allows itself. When"),
    ((600, 20), None, "called 2.0% of them worse. No model had a clearly weaker one below it, so this study cannot say how often a real loss is caught."),
    ((None, None), None, "Too few runs were completed to try the release checks with five runs of each version.")])
def test_release_check_outcomes(same, swap, text):
    gates = [gate("same", *same)] + ([gate("weaker", *swap, other="olmo-2-1b")] if swap else [])
    assert text in report.release_sentence(tables(gates=gates))


def test_warnings_and_calls_for_more_runs_are_told():
    text = report.release_sentence(tables(gates=[gate("same", 600, 20, warns=300, disagree=40, short=7)]))
    assert "worse. In 34.0% it only warned that it cannot tell. In 0.7% it stopped the release and asked for more runs. No model" in text


def test_the_table_fits_a_phone_and_shows_every_answer():
    gates = [gate("same", 600, 20, size, warns=300, disagree=40, short=7) for size in (1, 3, 5)] + [gate("same", None, None, 10)]
    gates += [gate("weaker", 1000, 1000, size, other="olmo-2-1b") for size in analysis.GROUPS]
    lines = report.release_table(tables(gates=gates)).splitlines()
    assert lines[:8] == ["| Runs of each version | 1 | 3 | 5 | 10 |", "| --- | ---: | ---: | ---: | ---: |", "| **Nothing changed** |  |  |  |  |",
                         "| Simple check: blocks | 60.0 | 60.0 | 60.0 | - |", "| TallyLock: worse | 2.0 | 2.0 | 2.0 | - |", "| TallyLock: warns | 34.0 | 34.0 | 34.0 | - |",
                         "| TallyLock: more runs needed | 0.7 | 0.7 | 0.7 | - |", "| TallyLock: not worse | 63.3 | 63.3 | 63.3 | - |"]
    assert lines[8:11] == ["| **The next weaker model** |  |  |  |  |", "| Simple check: blocks | 100 | 100 | 100 | 100 |", "| TallyLock: worse | 100 | 100 | 100 | 100 |"]
    assert report.left_out(tables(gates=gates)) == " The column for 10 leaves out 1 of the 1 pairings of a model and a test: failed runs left too few there."
    assert report.left_out(tables()) == ""
    rare = report.release_table(tables(gates=[gate("same", 600, 0, model=model) for model in FIVE] + [gate("same", 600, 1, test="mmlu_pro")]))
    assert "| TallyLock: worse | - | - | &lt;0.1 | - |" in rare and "| TallyLock: not worse | - | - | &gt;99.9 | - |" in rare


def test_the_notes_speak_against_the_rule_when_they_must():
    fine = [gate("same", 600, 20, size) for size in (1, 3, 5)]
    assert report.limit_note(tables(gates=fine)).endswith("all 2 results behind them are within that limit too; the highest is 2.0% (Qwen3-4B on GSM8K, 3 runs of each version).")
    bad = [*fine, gate("same", 600, 48, 10, model="olmo-2-1b", test="mmlu_pro")]
    assert report.limit_note(tables(gates=bad)).endswith("1 of the 3 results behind them is above that limit, the highest with 4.8% (OLMo 2 1B on MMLU-Pro, 10 runs of each version).")
    assert "2 of the 3 results behind them are above" in report.limit_note(tables(gates=[*bad[:2], bad[3], gate("same", 600, 40, 10)]))
    assert "all 2 results behind them are above that limit, the highest with 4.8%" in report.limit_note(tables(gates=[bad[3], gate("same", 600, 40, 10)]))
    assert report.swap_note(tables()) == "The one swap to a weaker model cost 5.0 points. A smaller loss is harder to find."
    assert report.swap_note(tables(gates=fine)) == "No model had a clearly weaker one below it on the same test, so there was no real loss to look for."


def test_failed_runs_and_other_gpus_are_told():
    result = tables()
    assert report.runs_note(result) == "All 250 runs were completed. Every model ran on one NVIDIA L4."
    result["plans"][0]["completed"] = 19
    assert "250 runs were made, and 1 of them failed. The failed one stays in the record, has no score and was not repeated." in report.runs_note(result)
    result["plans"][1]["completed"] = 18
    result["plans"][2]["server"] = "Server: vllm 1, on one NVIDIA A100-SXM4-40GB. Number format bfloat16."
    text = report.runs_note(result)
    assert "3 of them failed. The failed ones stay in the record, have no score and were not repeated." in text
    assert "Qwen3-4B ran on one NVIDIA A100-SXM4-40GB." in text and "ran on one NVIDIA L4." in text


def test_numbers_never_look_like_none_or_all():
    assert [report.number(value) for value in (F(0), F(1), F(1, 100000), F(99999, 100000), F(1234, 100000), 0.5)] == [
        "0", "100", "less than 0.1", "more than 99.9", "1.2", "50.0"]
    assert report.between([F(0), F(1, 100)]) == "up to 1.0" and report.between([F(1, 100), F(1001, 100000)]) == "1.0"
    assert report.between([F(0), F(1, 10000)]) == "less than 0.1" and report.between([F(1, 100), F(3, 100)]) == "1.0 to 3.0"


def test_every_mix_of_outcomes_reads_as_text():
    """Many extreme tables: the block never shows a hole, and it has five sentences and one table."""
    dice, small = random.Random(3), [F(0), F(1, 100000), F(1, 1000), F(1, 40), F(1, 4)]
    counts = [0, 1, 30, 35, 36, 500, 999, 1000]
    for number, (gap, cold, wrong) in enumerate(product(small, small, small)):
        gates = []
        for size in analysis.GROUPS:
            warns, short = dice.choice((0, 0, 400)), dice.choice((0, 0, 1))
            gates.append(gate("same", dice.choice(counts), dice.choice(counts[:5]), size, warns=warns, short=short))
            if number % 3:
                gates.append(gate("weaker", dice.choice(counts), dice.choice(counts), size, other="olmo-2-1b"))
        rows = [spread(model, test, "main", gap, gap * 3) for model in FIVE for test in ("gsm8k", "mmlu_pro")]
        rows += [spread(model, arm="greedy", gap=dice.choice((F(0), cold))) for model in FIVE]
        text = report.block(tables(spread=rows, best_of=[best(dice.choice(small))], gates=gates, ranking=[pair(wrong), pair(wrong, clear=bool(number % 2))]))
        assert not re.search(r"None|nan|  [a-z]|%%|\(\)|\u2014|\u2013|up to less|up to up|\$|\{|\}", text), text
        assert len(re.findall(r"^\d\. .+\.$", text, re.M)) == 5 and len(re.findall(r"^\| ---", text, re.M)) == 1


def test_the_pictures_name_the_models_as_the_text_does(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    plans = [adapter.Plan(test, model, "main", ["a", "b"], [[1, 0], [1, 1]], 2, "lock", "commit", None) for model in FIVE for test in ("gsm8k", "mmlu_pro")]
    monkeypatch.setattr(analysis, "read", lambda folder: plans)
    report.draw(tmp_path, tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["runs-gsm8k.png", "runs-gsm8k.svg", "runs-mmlu_pro.png", "runs-mmlu_pro.svg"]
    picture = (tmp_path / "runs-gsm8k.svg").read_text()
    assert all(f"<!-- {name} -->" in picture for name in report.MODELS.values()) and "<!-- MMLU" not in picture
    assert [plan.model for plan in plans[::2]] == FIVE


def test_the_readme_is_written_and_checked(tmp_path, capsys):
    results, readme = tmp_path / "results", tmp_path / "README.md"
    results.mkdir()
    (results / "tables.json").write_text(json.dumps(analysis.plain(tables())))
    readme.write_text(f"before\n{report.BEGIN}old\n{report.END}after\n")
    assert report.main([str(results), str(readme), "--check"]) == 1
    assert report.main([str(results), str(readme)]) == 0
    text = readme.read_text()
    assert text.startswith(f"before\n{report.BEGIN}## The answer\n") and text.endswith(f"{report.END}after\n") and "old\n" not in text
    assert report.main([str(results), str(readme), "--check"]) == 0
    readme.write_text(text.replace("0.8 to 1.2", "0.1 to 0.2"))
    capsys.readouterr()
    assert report.main([str(results), str(readme), "--check"]) == 1 and "+1. Two runs of the same model on the same test were 0.8 to 1.2" in capsys.readouterr().out
    readme.write_text("no lines")
    with pytest.raises(SystemExit, match="does not have the two report lines"):
        report.main([str(results), str(readme)])


def test_the_readme_of_this_repository_says_what_the_tables_say():
    root = Path(__file__).resolve().parent.parent
    if (root / "results/tables.json").is_file():
        assert report.main([str(root / "results"), str(root / "README.md"), "--check"]) == 0
    else:
        assert "No result is known yet." in (root / "README.md").read_text().split(report.BEGIN)[1].split(report.END)[0]
