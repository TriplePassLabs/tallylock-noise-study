"""Fix the date in a chat template. Some templates put today's date in every prompt, so the prompt would change
from day to day; the study writes one date in, and changes nothing else.

    python chat_template.py REPO REVISION DATE OUT     # needs huggingface_hub; writes OUT only when a date was fixed
"""
from datetime import datetime
import json
from pathlib import Path
import re
import sys

_NOW = re.compile(r"""strftime_now\(\s*(['"])(.*?)\1\s*\)""")


def freeze(template: str, day: datetime) -> str:
    """The template with every strftime_now(format) call replaced by the text it gives on that day."""
    out = _NOW.sub(lambda match: json.dumps(day.strftime(match.group(2))), template)
    if "strftime_now" in out:
        raise ValueError("the template uses strftime_now in a way this script does not know")
    return out


def main(argv: list) -> int:
    from huggingface_hub import hf_hub_download, list_repo_files
    repo, revision, date, out = argv
    if "chat_template.jinja" in list_repo_files(repo, revision=revision):
        template = Path(hf_hub_download(repo, "chat_template.jinja", revision=revision)).read_text(encoding="utf-8")
    else:
        config = json.loads(Path(hf_hub_download(repo, "tokenizer_config.json", revision=revision)).read_text(encoding="utf-8"))
        template = config["chat_template"]
    fixed = freeze(template, datetime.strptime(date, "%d %B %Y"))
    if fixed != template:
        Path(out).write_text(fixed, encoding="utf-8")
    print(f"{repo}: {'date fixed to ' + date if fixed != template else 'no date in the template'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
