"""The parts of the smoke test that need no GPU."""
import json

import pytest

import drive
import smoke

METRICS = """# HELP vllm:generation_tokens_total Number of generation tokens processed.
vllm:generation_tokens_total{engine="0",model_name="m"} 1200.0
vllm:generation_tokens_total{engine="1",model_name="m"} 34.0
vllm:generation_tokens_created{engine="0",model_name="m"} 1.7e+09
vllm:num_requests_running{engine="0",model_name="m"} 128.0
"""


def test_metrics_are_summed_by_exact_name():
    assert drive.metric(METRICS, "vllm:generation_tokens_total") == 1234
    assert drive.metric(METRICS, "vllm:num_requests_running") == 128
    assert drive.metric(METRICS, "vllm:generation_tokens") is None


def test_only_busy_samples_count_for_the_speed():
    meter = smoke.Meter.__new__(smoke.Meter)
    meter.on, meter.thread = True, type("Done", (), {"join": lambda self: None})()
    meter.samples = [(0.0, 0, 128, 0.5, 0), (1.0, 3000, 128, 0.6, 0), (2.0, 6000, 120, 0.4, 0), (4.0, 7000, 10, 0.1, 1)]
    assert meter.stop() == {"speed": {128: 3000, 10: 500}, "tokens_a_second_busy": 3000, "busy_seconds": 2.0, "tokens_a_second_all": 1750, "kv_cache_peak": 0.6,
                            "preemptions": 1}


def test_the_speed_table_is_read_on_straight_lines():
    table = {"4": 100, "20": 420, "120": 1420}
    assert smoke.speed_at(table, 2) == 50 and smoke.speed_at(table, 4) == 100 and smoke.speed_at(table, 12) == 260
    assert smoke.speed_at(table, 70) == 920 and smoke.speed_at(table, 128) == 1420


def test_a_run_takes_its_tokens_at_full_speed_and_a_slow_end():
    # 10 tokens a second for each request in flight: an answer of 100 tokens takes 10 s whatever else runs.
    table = {1: 10, 2: 20}
    assert smoke.run_seconds([100], table, 2) == pytest.approx(10)
    assert smoke.run_seconds([100, 100, 100, 100], table, 2) == pytest.approx(20)
    assert smoke.run_seconds([100, 300, 100], table, 2) == pytest.approx(30)
    # A server that is no faster with two requests than with one: the total is what counts.
    assert smoke.run_seconds([100, 300], {1: 10, 2: 10}, 2) == pytest.approx(40)


def test_the_estimate_covers_every_run_of_the_model():
    config = json.loads((drive.ROOT / "study.json").read_text())
    mine = drive.plans(config, ["olmo-2-1b"])
    found = {"speed": {128: 2560}, "start_seconds": 36, "runs": {}}
    got = smoke.estimate(config, "olmo-2-1b", found, {"gsm8k": 1280, "mmlu_pro": 1280}, {plan["name"]: [200] for plan in mine})
    # 50 runs of 1,280 answers of 200 tokens, 128 at a time at 20 tokens a second each: 10 waves of 10 s, and the start.
    assert got == {"million_tokens": 12.8, "hours": round((50 * 100 + 36) / 3600, 2)}
    assert smoke.estimate(config, "olmo-2-1b", {**found, "speed": {}}, {}, {}) == {}
    assert smoke.estimate(config, "olmo-2-1b", {**found, "runs": {"x": {"failed": "why"}}}, {}, {}) == {}
