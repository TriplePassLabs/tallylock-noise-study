"""The analysis on made-up runs with known answers, each formula against a count of every case."""
from fractions import Fraction
from itertools import combinations, product
import json
import random
import statistics

import pytest

pytest.importorskip("tallylock")
import analysis
import tallylock_adapter as adapter

F = Fraction


def plan(model, runs, test="t", arm="main"):
    return adapter.Plan(test, model, arm, [f"c{index:03d}" for index in range(len(runs[0]))], runs, len(runs), "lock", "commit", None)


def flaky(model, chances, runs=20, seed=0, **more):
    """Runs of a model where case i passes with its own chance."""
    dice = random.Random(f"{model}{seed}")
    return plan(model, [[int(dice.random() < chance) for chance in chances] for _ in range(runs)], **more)


def sample(size=20, seed=1, values=9):
    dice = random.Random(seed)
    return [F(dice.randrange(values), 10) for _ in range(size)]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("count", (1, 2, 3, 5, 8))
def test_best_of_n_equals_the_mean_over_every_draw(seed, count):
    scores = sample(8, seed)
    every = [max(draw) for draw in combinations(scores, count)]
    assert analysis.best_of(scores, count) == F(sum(every), len(every)) - F(sum(scores), len(scores))


def test_best_of_n_by_hand():
    # Two of three runs 0, 1, 2: the best is 1, 2, 2, so 5/3, and the mean is 1.
    assert analysis.best_of([F(0), F(1), F(2)], 2) == F(2, 3)
    assert analysis.best_of([F(1, 2)] * 20, 10) == 0


def test_spread_against_the_statistics_module():
    scores = sample()
    row = analysis.spread(scores)
    assert row["mean"] == statistics.mean(scores) and row["sd"] == pytest.approx(statistics.stdev(map(float, scores)))
    every = sorted(abs(a - b) for a, b in combinations(scores, 2))
    assert len(every) == 190 and row["mean_gap"] == statistics.mean(every) and row["gap_95"] == every[180]
    assert row["range"] == max(scores) - min(scores)


def test_percentile_is_the_nearest_rank():
    assert analysis.percentile(list(range(1, 101)), 95) == 95
    assert analysis.percentile(list(range(1, 46)), 95) == 43      # 0.95 * 45 = 42.75
    assert analysis.percentile([7], 95) == 7


def test_wrong_order_counts_pairings_and_halves_ties():
    high, low = [F(3), F(5)], [F(2), F(4)]
    # 3 beats 2 and loses to 4; 5 beats both: one of four is wrong.
    assert analysis.wrong_order(high, low) == F(1, 4) == analysis.wrong_order(low, high)
    assert analysis.wrong_order([F(3), F(5)], [F(3), F(3)]) == F(1, 4)
    left, right = sample(20, 3), sample(20, 4)
    sign = 1 if sum(left) > sum(right) else -1
    wrong = sum(F(1, 2) if a == b else F((a - b) * sign < 0) for a, b in product(left, right))
    assert analysis.wrong_order(left, right) == wrong / 400
    with pytest.raises(ValueError):
        analysis.wrong_order([F(1)], [F(1)])


def test_ranking_reports_unclear_pairs_apart():
    chances = [0.5] * 200
    plans = [flaky("strong", [0.9] * 200), flaky("twin-a", chances), flaky("twin-b", chances, seed=5)]
    rows = {(row["higher"], row["lower"]): row for row in analysis.ranking(plans)}
    assert len(rows) == 3
    for (high, low), row in rows.items():
        assert row["clearly_apart"] is (high == "strong") and row["gap"] >= 0
        assert row["wrong"] == 0 if high == "strong" else 0 < row["wrong"] <= F(1, 2)


def test_next_weaker_skips_a_model_that_is_not_clearly_apart():
    plans = [flaky("a", [0.8] * 300), flaky("a2", [0.8] * 300, seed=9), flaky("b", [0.6] * 300), flaky("c", [0.3] * 300)]
    assert analysis.next_weaker(plans[0], plans).model == "b"
    assert analysis.next_weaker(plans[2], plans).model == "c"
    assert analysis.next_weaker(plans[3], plans) is None


def test_draws_with_nothing_changed_never_share_a_run():
    tagged = plan("m", [[index] for index in range(20)])
    seen = set()
    for left, right in analysis.draws("same", tagged, tagged, 5, 200):
        groups = {run[0] for run in left}, {run[0] for run in right}
        assert len(groups[0]) == len(groups[1]) == 5 and not groups[0] & groups[1]
        seen |= groups[0] | groups[1]
    assert seen == set(range(20))
    assert list(analysis.draws("same", tagged, tagged, 3, 5)) == list(analysis.draws("same", tagged, tagged, 3, 5))


def test_the_exact_rule_blocks_any_lower_mean_or_worst_run():
    cases = ["a", "b", "c", "d"]
    high, low = [1, 1, 1, 0], [1, 1, 0, 0]
    assert adapter.verdict("exact", [high], [high], cases) == "not_worse"
    assert adapter.verdict("exact", [high], [low], cases) == "worse"
    assert adapter.verdict("exact", [low], [high], cases) == "not_worse"
    # Same mean, but one run is lower than any baseline run.
    assert adapter.verdict("exact", [high, high], [[1, 1, 1, 1], low], cases) == "worse"


def test_the_exact_rule_on_one_run_blocks_every_lower_score():
    model = flaky("m", [0.5] * 40)
    scores = model.scores
    lower = sum(b < a for a, b in product(scores, scores) if a is not b)
    found = sum(adapter.verdict("exact", left, right, model.cases) == "worse" for left, right in analysis.draws("same", model, model, 1, 4000))
    assert found / 4000 == pytest.approx(lower / 380, abs=0.03)


def noise():
    return pytest.importorskip("tallylock.noise", reason="needs TallyLock 0.3")


def test_the_noise_rule_lets_noise_pass_and_catches_a_real_drop():
    noise()
    good, bad = flaky("good", [0.8] * 150), flaky("bad", [0.5] * 150)
    same = analysis.gate_row(("same", good, good, 3, 100))
    weaker = analysis.gate_row(("weaker", good, bad, 3, 100))
    assert same["noise"]["worse"] <= 8 < 30 < same["exact"]["worse"]
    assert weaker["noise"]["worse"] == weaker["exact"]["worse"] == 100


def test_all_tables_from_made_up_plans(tmp_path):
    noise()
    plans = [flaky(model, [level] * 60, test=test) for test in ("gsm8k", "mmlu_pro") for model, level in (("a", 0.8), ("b", 0.4))]
    plans.append(flaky("a", [0.8] * 60, runs=10, test="gsm8k", arm="greedy"))
    result = analysis.analyse(plans, count=5)
    assert [len(result[key]) for key in ("plans", "spread", "best_of", "ranking")] == [5, 5, 5, 2]
    assert len(result["gates"]) == 4 * 4 + 2 * 4
    assert analysis.analyse(plans, count=5, workers=2) == result
    text = analysis.markdown(result)
    assert "| gsm8k | a | greedy | 10 |" in text and "None." in text and "\u2014" not in text
    json.dumps(analysis.plain(result))


def test_a_plan_with_failed_runs_uses_the_runs_it_has():
    noise()
    short = flaky("m", [0.5] * 20, runs=18)
    assert analysis.gate_row(("same", short, short, 10, 5))["noise"] is None
    assert sum(analysis.gate_row(("same", short, short, 5, 5))["noise"].values()) == 5
    assert analysis.spread(short.scores)["runs"] == 18


def test_figures_are_drawn_and_repeatable(tmp_path):
    noise()
    pytest.importorskip("matplotlib")
    import figures
    plans = [flaky(model, [level] * 60, test=test) for test in ("gsm8k", "mmlu_pro") for model, level in (("a", 0.8), ("b", 0.4))]
    plans.append(flaky("a", [0.8] * 60, runs=10, test="gsm8k", arm="greedy"))
    result = analysis.analyse(plans, count=5)
    for folder in (tmp_path / "one", tmp_path / "two"):
        folder.mkdir()
        figures.draw(plans, result, folder)
    names = sorted(path.name for path in (tmp_path / "one").iterdir())
    assert names == ["best_of_n.png", "best_of_n.svg", "gates.png", "gates.svg", "runs.png", "runs.svg"]
    assert all((tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes() for name in names)


def test_a_bad_baseline_run_is_counted_as_runs_disagree():
    noise()
    cases = [f"c{index:03d}" for index in range(400)]
    good, lower = [1] * 380 + [0] * 20, [1] * 340 + [0] * 60
    bad = [0] * 300 + [1] * 100
    if "runs_disagree" not in __import__("tallylock.noise", fromlist=["noise"]).pass_rate([good] * 5, [good] * 5, "0", cases):
        pytest.skip("needs TallyLock 0.3.0b1")
    assert adapter.verdict("noise", [good] * 5, [good] * 5, cases) == "not_worse"
    # One terrible baseline run pulls the baseline's mean below a candidate that is really worse.
    assert adapter.verdict("noise", [good] * 4 + [bad], [lower] * 5, cases) == "runs_disagree"
    assert adapter.verdict("noise", [good] * 5, [lower] * 5, cases) == "worse"


def test_two_kinds_of_server_for_one_model_are_refused(tmp_path, monkeypatch):
    plans = [plan("m", [[1, 0]] * 2), plan("m", [[1, 0]] * 2, arm="greedy")]
    for index in range(2):
        (tmp_path / f"{index}.tallylock.json").touch()
    monkeypatch.setattr(adapter, "load", lambda path: plans[int(path.name[0])])
    assert analysis.read(tmp_path) == plans
    plans[1].server = "another GPU"
    with pytest.raises(SystemExit, match="more than one server of m"):
        analysis.read(tmp_path)
