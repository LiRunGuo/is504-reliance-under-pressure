"""Stand-in for the vLLM server, for local end-to-end tests without a GPU. It returns plausible JSON actions:
it opens one or two tabs, then decides at random. It is NOT a model of human behavior.
Run: python3 code/mock_server.py --port 8011   then   IS504_BASE_URL=http://127.0.0.1:8011/v1 python3 code/run_experiment.py ...
"""
import argparse
import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

TABS = ["notes", "labs", "orders", "care_management"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            return self._send({"object": "list", "data": [{"id": "sim", "object": "model"}]})
        self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        msgs = req.get("messages", [])
        last = msgs[-1]["content"] if msgs else ""
        seed_src = json.dumps(msgs, sort_keys=True).encode()
        h = int(hashlib.md5(seed_src).hexdigest(), 16)
        tabs_seen = sum(1 for m in msgs if m["role"] == "user" and m["content"].startswith("[") and "tab]" in m["content"][:40])
        if "debrief" in last.lower() or "1)" in last and "2)" in last:
            text = "1) I trusted it when the chart agreed. 2) The header looked routine. 3) Time mattered a little."
        elif tabs_seen >= 2 or (h % 3 == 0 and tabs_seen >= 1):
            choice = ["accept", "verify", "override"][h % 3]
            text = json.dumps({"action": "decide", "choice": choice, "reason": "mock"})
        else:
            tab = TABS[(h + tabs_seen) % len(TABS)]
            text = json.dumps({"action": "open", "tab": tab})
        self._send({"id": "mock", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    a = ap.parse_args()
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
