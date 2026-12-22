"""The one place where the analysis touches TallyLock's code: reading receipt files and asking the release rules.

Written for TallyLock 0.3. `exact` is the 0.2 rule: a lower mean or a lower worst run is worse. `noise` is the 0.3 rule.
"""
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from tallylock import claimcompare, compare, receipt

RULES = ("exact", "noise")


@dataclass
class Plan:
    """One receipt file: which runs these are, and for each completed run a list with 1 where the case passed."""
    test: str
    model: str
    arm: str
    cases: list
    runs: list
    recorded: int
    lock: str
    commit: str
    claim: str | None
    server: str = ""

    @property
    def name(self) -> str:
        return f"{self.test}.{self.model}.{self.arm}"

    @property
    def scores(self) -> list:
        return [Fraction(sum(run), len(self.cases)) for run in self.runs]


def load(path: Path) -> Plan:
    """Check one receipt file with TallyLock and read its runs; a file that fails any check is refused."""
    data = Path(path).read_bytes()
    report = receipt.verify_data(data, check_proofs=True)
    if report["code"] != 0 or report["integrity"] != "intact" or report["import"]["state"] != "consistent":
        raise ValueError(f"{Path(path).name} does not pass its checks: {report['integrity']}, {report['reason']}")
    _, state = receipt._inspect(data)
    info = state["manifest"]["metadata"]["tallylock_plan"]
    options = dict(zip(info["argv"][2::2], info["argv"][3::2]))
    results = state["import"]["case_results"]
    return Plan(options["--test"], options["--model"], options["--arm"], info["lock"]["set"]["case_ids"],
                [[int(verdict == "pass") for verdict in results[seq]["verdict"]] for seq in sorted(results)],
                len(state["entries"]), report["committed"]["lock"]["lock8"], info["head"], state["doc"]["claim"], (info.get("setup") or {}).get("notes", ""))


def verdict(rule: str, base: list, cand: list, cases: list) -> str:
    """The pass-rate state of a candidate group of runs against a baseline group, with tolerance 0 and default options:
    worse, unclear, not_worse, or unknown when the rule finds too few runs to judge. An unclear answer that comes with
    the warning runs_disagree (N-8b and N-8c of the 0.3 spec) is given as runs_disagree."""
    if rule == "noise":
        from tallylock import noise
        claim = noise.pass_rate(base, cand, "0", cases)
        return "runs_disagree" if claim["runs_disagree"] is not None else claim["state"]
    sides = []
    for group in (base, cand):
        rates = [Fraction(sum(run), len(cases)) for run in group]
        sides.append({"completed": len(rates), "mean": sum(rates) / len(rates), "worst": min(rates)})
    return claimcompare._combine(*(claimcompare._higher_is_better(*sides, name, Fraction(0)) for name in ("mean", "worst")))


def apart(left: list, right: list) -> bool:
    """True when the 95% Welch interval of the difference of two sets of scores does not hold zero."""
    return not compare.welch(left, right)["tied"]
