"""A stand-in for `tallylock run --lock --import --repeat`, `refresh`, `export` and `verify`, for the driver tests only.

It keeps the same files the driver reads: a plan manifest with its command, and a ledger with one line a run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main(argv):
    plans = Path(".tallylock/plans")
    if argv[0] == "run":
        options, command = dict(zip(argv[1::2], argv[2::2])), argv[argv.index("--") + 1:]
        plan = plans / hashlib.sha256(json.dumps(command).encode()).hexdigest()
        plan.mkdir(parents=True, exist_ok=True)
        (plan / "manifest.json").write_text(json.dumps({"metadata": {"tallylock_plan": {"argv": command}}}))
        ledger = plan / "ledger.jsonl"
        lines = ledger.read_text().splitlines() if ledger.exists() else []
        for _ in range(int(options["--repeat"])):
            seq = len(lines) + 1
            assert seq <= int(options["--max-attempts"])
            code = subprocess.run([arg.replace("{seed}", str(seq)) for arg in command]).returncode
            results = Path(options["--import"].partition(":")[2])
            outcome = "completed" if results.exists() else "failed"
            lines.append(json.dumps({"seq": seq, "outcome": outcome, "exit_code": code}))
            ledger.write_text("".join(line + "\n" for line in lines))
        print(json.dumps({"plan_id": plan.name, "code": 0, "score": "secret-score"}))
    elif argv[0] == "refresh":
        print(json.dumps({"code": 0}))
    elif argv[0] == "export":
        Path(argv[argv.index("--out") + 1]).write_text("{}")
        print(json.dumps({"code": 0}))
    elif argv[0] == "verify":
        bad = Path("spoil").exists() and "greedy" in argv[1]
        print(json.dumps({"code": 1 if bad else 0, "integrity": "broken" if bad else "intact", "import": None if bad else {"state": "consistent"}}))


main(sys.argv[1:])
