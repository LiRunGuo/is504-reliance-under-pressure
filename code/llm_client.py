"""Minimal client for an OpenAI-compatible chat endpoint (the vLLM server started on Yokota)."""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (read at call time so run_experiment.py can override the model and URL)


def chat(messages, seed=None, base_url=None, model=None, retries=3):
    base_url = base_url or config.BASE_URL
    model = model or config.MODEL_NAME
    body = {"model": model, "messages": messages, "temperature": config.TEMPERATURE,
            "top_p": config.TOP_P, "max_tokens": config.MAX_TOKENS}
    if seed is not None:
        body["seed"] = int(seed)
    data = json.dumps(body).encode("utf-8")
    last_err = None
    for attempt in range(retries):
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT_S) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            return out["choices"][0]["message"]["content"] or ""
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chat request failed after {retries} attempts: {last_err}")


def wait_until_ready(base_url=None, timeout_s=900):
    """Poll the server's /models endpoint until it answers (used when the server starts in the same job)."""
    url = (base_url or config.BASE_URL).rstrip("/") + "/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(5)
    raise RuntimeError(f"server at {url} not ready after {timeout_s} s")
