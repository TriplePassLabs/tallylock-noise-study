"""Long steps: they speak, they end by their own limit, and a failure shows the end of its log."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import subprocess
import sys
import threading
import time

import pytest

import drive
import fetch_wheels
from fake_server import serve


@pytest.fixture
def work(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(drive, "POLL", 0.05)
    monkeypatch.setattr(drive, "BEAT", 0.2)
    return tmp_path


def alive(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def test_a_hanging_step_is_ended_with_its_children_and_shows_its_log(work, capsys):
    child = work / "child.pid"
    script = (f"import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
              f"open({str(child)!r}, 'w').write(str(p.pid)); print('fetching part 7', flush=True); time.sleep(60)")
    started = time.monotonic()
    with pytest.raises(SystemExit, match="slow-thing: stopped after its limit of 1 s(.|\n)*fetching part 7"):
        drive.step("slow-thing", [sys.executable, "-c", script], 1, work)
    assert time.monotonic() - started < 30
    time.sleep(0.2)
    assert not alive(int(child.read_text()))
    shown = capsys.readouterr().out
    assert "slow-thing: started, at most 1 s" in shown and "s, fetching part 7" in shown


def test_a_failing_step_shows_the_end_of_its_log(work):
    with pytest.raises(SystemExit) as error:
        drive.step("build", [sys.executable, "-c", "print('\\n'.join(f'line {n}' for n in range(50))); raise SystemExit(4)"], 30, work)
    text = str(error.value)
    assert "build: failed with code 4" in text and "line 49" in text and "line 35" in text and "line 34" not in text


def test_a_good_step_says_how_long_it_took(work, capsys):
    drive.step("quick", [sys.executable, "-c", "pass"], 30, work)
    assert "quick: done in 0 s" in capsys.readouterr().out


def test_a_server_that_never_gets_healthy_ends_with_its_log(work, monkeypatch):
    monkeypatch.setattr(drive, "PORT", 18124)
    monkeypatch.setattr(drive, "START_SECONDS", 1)
    server = drive.Server("qwen3-1.7b", work, [sys.executable, "-c", "import time; print('loading weights 3 of 8', flush=True); time.sleep(60)"])
    with pytest.raises(SystemExit, match="does not start: 1 starts in 1 s(.|\n)*loading weights 3 of 8"):
        server.__enter__()
    assert server.process.poll() is not None


def test_a_server_that_dies_at_once_does_not_wait_for_the_limit(work, monkeypatch):
    monkeypatch.setattr(drive, "PORT", 18125)
    started = time.monotonic()
    with pytest.raises(SystemExit, match="6 starts in(.|\n)*no GPU here"):
        drive.Server("qwen3-1.7b", work, [sys.executable, "-c", "raise SystemExit('no GPU here')"]).__enter__()
    assert time.monotonic() - started < 60


def test_a_hanging_tallylock_is_ended(work, monkeypatch):
    study = drive.Study.__new__(drive.Study)
    study.work, study.tallylock = work, [sys.executable, "-c", "import time; time.sleep(60)"]
    with pytest.raises(SystemExit, match="tallylock run was stopped after its limit of 1 s"):
        study.call("run", limit=1)


def test_the_pulse_tells_the_speed_and_no_scores(work, capsys):
    count = [0]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            count[0] += 100
            data = f'vllm:generation_tokens_total{{m="x"}} {count[0]}\nvllm:num_requests_running{{m="x"}} 64\n'.encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with drive.Pulse(f"http://127.0.0.1:{server.server_port}", "gsm8k", 0.1):
        time.sleep(1)
    server.shutdown()
    shown = capsys.readouterr().out
    assert "gsm8k: 64 requests running, " in shown and "tokens a second" in shown


FILES = {"big.whl": os.urandom(300_000), "small.whl": b"tiny"}


def wheel_server(slow_first=False, broken=()):
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.strip("/")
            first, last = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            seen[name, first] = number = seen.get((name, first), 0) + 1
            if name in broken:
                self.send_error(503)
                return
            data = FILES[name][first:last + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if slow_first and number == 1 and first == 0:
                for index in range(0, len(data), 1000):
                    self.wfile.write(data[index:index + 1000])
                    self.wfile.flush()
                    time.sleep(0.05)
            else:
                self.wfile.write(data)

        def log_message(self, *args):
            pass

        def handle(self):
            try:
                super().handle()
            except ConnectionError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def wheels_of(server, **wrong):
    return [{"file": name, "url": f"http://127.0.0.1:{server.server_port}/{name}", "bytes": len(data),
             "sha256": wrong.get(name.split(".")[0], hashlib.sha256(data).hexdigest())} for name, data in FILES.items()]


@pytest.fixture
def small_parts(monkeypatch):
    monkeypatch.setattr(fetch_wheels, "PART", 100_000)
    monkeypatch.setattr(fetch_wheels, "TRIES", 3)


def test_wheels_arrive_in_parts_and_a_slow_part_is_asked_again(tmp_path, small_parts):
    server, seen = wheel_server(slow_first=True)
    said = []
    fetch_wheels.fetch(wheels_of(server), tmp_path, 60, said.append, part_seconds=0.3, every=0.2)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == FILES
    assert seen["big.whl", 0] == 2 and seen["big.whl", 100_000] == 1
    assert "every hash right" in said[-1] and any("asked again" in text for text in said)
    before = dict(seen)
    fetch_wheels.fetch(wheels_of(server), tmp_path, 60, said.append)      # nothing is fetched twice
    assert seen == before
    server.shutdown()


def test_a_wrong_wheel_and_a_dead_index_are_refused(tmp_path, small_parts):
    server, _ = wheel_server()
    with pytest.raises(SystemExit, match="big.whl does not have the pinned hash"):
        fetch_wheels.fetch(wheels_of(server, big="0" * 64), tmp_path / "a", 60, print)
    assert not (tmp_path / "a" / "big.whl").exists()
    server.shutdown()
    server, _ = wheel_server(broken=("big.whl",))
    with pytest.raises(SystemExit, match="big.whl: a part failed 3 times"):
        fetch_wheels.fetch(wheels_of(server), tmp_path / "b", 60, print)
    server.shutdown()


def test_the_download_ends_at_its_limit(tmp_path, small_parts, monkeypatch):
    server, _ = wheel_server(slow_first=True)
    started = time.monotonic()
    with pytest.raises(SystemExit, match="network is too slow"):
        fetch_wheels.fetch(wheels_of(server), tmp_path, 0.3, print, part_seconds=1.0, every=0.1)
    assert time.monotonic() - started < 20
    server.shutdown()


def test_the_wheel_list_covers_every_pinned_package_with_a_pinned_hash():
    import json
    import re
    pins = (fetch_wheels.ROOT / "requirements-server.txt").read_text()
    wheels = json.loads((fetch_wheels.ROOT / "wheels.json").read_text())
    names = re.findall(r"^([a-z0-9][a-z0-9._-]*)==", pins, re.M)
    assert len(wheels) == len(names) == len({item["file"] for item in wheels})
    assert all(f"sha256:{item['sha256']}" in pins and item["url"].startswith("https://files.pythonhosted.org/") for item in wheels)
    assert {item["file"].split("-")[0].replace("_", "-").replace(".", "-").lower() for item in wheels} == {
        name.replace("_", "-").replace(".", "-") for name in names}
