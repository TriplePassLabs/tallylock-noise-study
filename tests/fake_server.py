"""A tiny OpenAI-style server for tests: the reply is a function of the request, failures are planted by case text."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading


@contextmanager
def serve(answer, port=0):
    """answer(body, attempt) gives (status, reply object or raw bytes); attempt counts earlier equal requests."""
    seen, lock = {}, threading.Lock()
    log = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.reply(200, {"data": []})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                seen[raw] = attempt = seen.get(raw, 0) + 1
                log.append((self.path, json.loads(raw)))
            self.reply(*answer(json.loads(raw), attempt))

        def reply(self, status, value):
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads, request_queue_size = True, 256      # every client thread connects at once

    server = Server(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", log
    finally:
        server.shutdown()
        server.server_close()


def completion(text, finish="stop", tokens=7):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 11, "completion_tokens": tokens}}
