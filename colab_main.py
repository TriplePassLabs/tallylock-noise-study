"""The first script on a Colab machine: check out the study at one commit, then run drive.py from that checkout.

Inputs beside this file: study.bundle (a git bundle), and for the study itself a TallyLock wheel and perhaps
state.tar. Usage: python colab_main.py COMMIT DRIVE_ARGUMENTS...
"""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main() -> int:
    commit, arguments = sys.argv[1], sys.argv[2:]
    (HERE / "work").mkdir(exist_ok=True)
    study = HERE / "study"
    if not study.exists():
        subprocess.run(["git", "clone", "-q", str(HERE / "study.bundle"), str(study)], check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd=study, check=True)
    print(f"study at {commit}", flush=True)
    return subprocess.run([sys.executable, "-u", "drive.py", *arguments, "--work", str(HERE / "work")], cwd=study).returncode


if __name__ == "__main__":
    raise SystemExit(main())
