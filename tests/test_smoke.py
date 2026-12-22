"""The parts of the smoke test that need no GPU."""
import json

import drive
import smoke

METRICS = """# HELP vllm:generation_tokens_total Number of generation tokens processed.
vllm:generation_tokens_total{engine="0",model_name="m"} 1200.0
vllm:generation_tokens_total{engine="1",model_name="m"} 34.0
vllm:generation_tokens_created{engine="0",model_name="m"} 1.7e+09
vllm:num_requests_running{engine="0",model_name="m"} 128.0
"""


def test_metrics_are_summed_by_exact_name():
    assert smoke.metric(METRICS, "vllm:generation_tokens_total") == 1234
    assert smoke.metric(METRICS, "vllm:num_requests_running") == 128
    assert smoke.metric(METRICS, "vllm:generation_tokens") is None


def test_only_busy_samples_count_for_the_speed():
    meter = smoke.Meter.__new__(smoke.Meter)
    meter.on, meter.thread = True, type("Done", (), {"join": lambda self: None})()
    meter.samples = [(0.0, 0, 128, 0.5, 0), (1.0, 3000, 128, 0.6, 0), (2.0, 6000, 120, 0.4, 0), (4.0, 7000, 10, 0.1, 1)]
    assert meter.stop() == {"tokens_a_second_busy": 3000, "busy_seconds": 2.0, "tokens_a_second_all": 1750, "kv_cache_peak": 0.6,
                            "preemptions": 1}


def test_the_estimate_covers_every_run_of_the_model():
    config = json.loads((drive.ROOT / "study.json").read_text())
    run = {"tokens": 8000, "answered": 40}
    found = {"tokens_a_second_busy": 2000, "start_seconds": 0,
             "runs": {f"{plan['name']}.{seed}": run for plan in drive.plans(config, ["olmo-2-1b"]) for seed in smoke.SEEDS}}
    # 200 tokens an answer: 20 * 1319 + 20 * 1000 + 10 * 1319 answers.
    tokens = 200 * (30 * 1319 + 20 * 1000)
    got = smoke.estimate(config, "olmo-2-1b", found, {"gsm8k": 1319, "mmlu_pro": 1000})
    assert got == {"million_tokens": round(tokens / 1e6, 1), "hours": round(tokens / 2000 / 3600, 2)}
    assert smoke.estimate(config, "olmo-2-1b", {**found, "tokens_a_second_busy": None}, {}) == {}
