"""One run: ask a local model server every question of one test once, grade by program, write the results.

    python eval.py --test gsm8k --model qwen3-1.7b --arm main --seed 1

Writes results.jsonl (one line a question, the cases-jsonl-v1 shape) and raw/TEST.MODEL.ARM.SEED.jsonl.gz (every
answer in full). Both depend only on the server's answers, the questions and the arguments. The score is not
printed, so nobody watching a run sees it.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request
from urllib.parse import urlsplit

import grading

ROOT = Path(__file__).resolve().parent
RETRY = {408, 409, 425, 429}


class RequestFailed(Exception):
    """A request with no usable answer; retry says whether another try can help."""

    def __init__(self, message: str, retry: bool):
        super().__init__(message)
        self.retry = retry


class Client:
    """One kept-open connection a thread to an OpenAI-style server."""

    def __init__(self, base: str, timeout: float):
        parts = urlsplit(base)
        self.host, self.port, self.prefix, self.timeout = parts.hostname, parts.port, parts.path.rstrip("/"), timeout
        self.local = threading.local()

    def post(self, path: str, body: dict) -> dict:
        connection = getattr(self.local, "connection", None)
        if connection is None:
            connection = self.local.connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.request("POST", self.prefix + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
            reply = connection.getresponse()
            data = reply.read()
        except (OSError, http.client.HTTPException) as error:
            connection.close()
            raise RequestFailed(f"no reply: {type(error).__name__}", True) from None
        if reply.status != 200:
            raise RequestFailed(f"HTTP {reply.status}", reply.status >= 500 or reply.status in RETRY)
        try:
            return json.loads(data)
        except ValueError:
            raise RequestFailed("the reply is not JSON", True) from None


def wait_for_server(base: str, seconds: float, step: float = 2) -> bool:
    """True once the server says it is healthy; a server that is being started again gets time to come back."""
    parts, end = urlsplit(base), time.monotonic() + seconds
    while True:
        try:
            with urllib.request.urlopen(f"http://{parts.netloc}/health", timeout=10):
                return True
        except OSError:
            if time.monotonic() + step > end:
                return False
            time.sleep(step)


def load_config() -> dict:
    return json.loads((ROOT / "study.json").read_text())


def request_seed(seed: int, model: str, case: str) -> int:
    """Each question gets its own random stream, so two questions of one run never share their luck."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{model}:{case}".encode()).digest()[:4], "big") >> 1


def prompt_text(template: str, row: dict) -> str:
    options = "\n".join(f"({letter}) {option}" for letter, option in zip(grading.LETTERS, row.get("options", ())))
    # One pass over the template, so braces in a question are left alone.
    before, _, after = template.partition("{question}")
    return before + row["question"].strip() + after.replace("{options}", options, 1).rstrip("\n")


def request_body(config: dict, test: str, model: str, arm: str, seed: int, template: str, row: dict) -> dict:
    sampling = config["arms"][arm]
    return {"model": model, "messages": [{"role": "user", "content": prompt_text(template, row)}],
            "temperature": float(sampling["temperature"]), "top_p": float(sampling["top_p"]),
            "max_tokens": config["tests"][test]["max_tokens"], "seed": request_seed(seed, model, row["case"]),
            "chat_template_kwargs": {"enable_thinking": config["request"]["enable_thinking"]}}


def ask(client: Client, body: dict, tries: int, wait=time.sleep) -> dict:
    """The model's answer as text, finish reason and token counts, after at most tries requests."""
    for number in range(1, tries + 1):
        try:
            reply = client.post("/chat/completions", body)
            try:
                choice, usage = reply["choices"][0], reply["usage"]
                return {"text": choice["message"]["content"] or "", "finish": choice["finish_reason"],
                        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]}
            except (KeyError, IndexError, TypeError):
                raise RequestFailed("the reply has no answer", True) from None
        except RequestFailed as error:
            if not error.retry or number == tries:
                return {"error": f"{error} after {number} {'try' if number == 1 else 'tries'}"}
            wait(2 ** number)


def result_row(kind: str, row: dict, answer: dict, run: str) -> dict:
    """One cases-jsonl-v1 line. The run name keeps two runs with the same answers from being the same file."""
    if "error" in answer:
        return {"case": row["case"], "error": answer["error"], "run": run}
    passed, extracted = grading.grade(kind, answer["text"], row["answer"], answer["finish"] == "length")
    return {"case": row["case"], "pass": passed, "run": run, "metadata": {
        "extracted": extracted, "finish": answer["finish"], "completion_tokens": answer["completion_tokens"],
        "answer_sha256": hashlib.sha256(answer["text"].encode("utf-8", "surrogatepass")).hexdigest()}}


def encode(rows) -> bytes:
    return b"".join(json.dumps(row, ensure_ascii=True, separators=(",", ":")).encode() + b"\n" for row in rows)


def read_rows(path: Path) -> list:
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line]


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true", help="use the 40 smoke questions, which are not in the study")
    parser.add_argument("--server", default=os.environ.get("STUDY_SERVER", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--results", type=Path, default=Path("results.jsonl"))
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    args = parser.parse_args(argv)
    config = load_config()
    if args.model not in config["models"] or args.arm not in config["arms"] or args.test not in config["arms"][args.arm]["tests"]:
        parser.error("the study has no such test, model and arm")
    args.results.unlink(missing_ok=True)      # a failed run must not leave the results of the run before it
    test, limits = config["tests"][args.test], config["request"]
    rows = read_rows(ROOT / test["smoke_file" if args.smoke else "file"])
    template = (ROOT / test["prompt"]).read_text()
    if not wait_for_server(args.server, limits["server_wait_seconds"]):
        print("the server does not answer, so this run failed; no question was asked", file=sys.stderr)
        return 1
    client = Client(args.server, limits["timeout_seconds"])
    bodies = [request_body(config, args.test, args.model, args.arm, args.seed, template, row) for row in rows]
    started = time.monotonic()
    lost, allowed = [], limits["max_unanswered_percent"] * len(rows) / 100

    def one(body: dict) -> dict:
        if len(lost) > allowed:      # the run has failed already, so the rest need not wait for their time limits
            return {"error": "not asked, because the run had failed"}
        answer = ask(client, body, limits["tries"])
        if "error" in answer:
            lost.append(1)
        return answer

    with ThreadPoolExecutor(limits["in_flight"]) as pool:
        answers = list(pool.map(one, bodies))
    seconds = time.monotonic() - started
    raw = encode({"case": row["case"], "seed": body["seed"], **answer} for row, body, answer in zip(rows, bodies, answers))
    run = f"{'smoke.' if args.smoke else ''}{args.test}.{args.model}.{args.arm}.{args.seed}"
    name = f"{run}.jsonl.gz"
    write(args.raw / name, gzip.compress(raw, 9, mtime=0))
    unanswered = sum("error" in answer for answer in answers)
    tokens = sum(answer.get("completion_tokens", 0) for answer in answers)
    print(f"{args.test} {args.model} {args.arm} seed {args.seed}: {len(rows) - unanswered} of {len(rows)} answered, "
          f"{sum(answer.get('finish') == 'length' for answer in answers)} cut off, {tokens} tokens")
    print(f"raw answers {name} sha256 {hashlib.sha256(raw).hexdigest()} before compression")
    print(f"{seconds:.1f} s, {tokens / seconds:.0f} tokens a second", file=sys.stderr)
    if unanswered * 100 > limits["max_unanswered_percent"] * len(rows):
        print("too many questions have no answer, so this run failed; no results were written", file=sys.stderr)
        return 1
    write(args.results, encode(result_row(test["kind"], row, answer, run) for row, answer in zip(rows, answers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
