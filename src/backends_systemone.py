"""Backend for the System One contract (POST /v1/systemone), shared by Kev, Strands Decider, Baseten (Bison-1),
Cloudflare Workers AI (Clef 2), Jev and Ollama-served models.

One request = one `choice` question with one option key per presented position. Option keys are the labels
A, B, C, ... in presentation order, so the position of every option is known and the response is mapped back by
position (the grid code maps positions to original options afterwards via conditions.to_original).

Request body:
    {"model": ..., "state": <item text>,
     "questions": {"q": {"type": "choice", "instructions": <paraphrase>, "criteria": {"A": <text>, "B": <text>}}}}
Response (Workers AI wraps it in {"result": ...}):
    {"model": ..., "answers": {"q": {"type": "choice", "choice": ..., "probabilities": {...}, "confidence": ...}},
     "usage": {...}, "latency_ms": ...}

Config keys (see configs/endpoints.example.yaml):
    url            full URL of the endpoint (required)
    model          model string sent in the body (required)
    api_key_env    NAME of the env var holding the bearer key (optional; the key itself never goes in a file)
    timeout_s      per-request timeout, default 60
    max_retries    retries on 429/5xx/network errors, default 6
    backoff_s      first backoff in seconds, doubles per retry (capped at 60), default 1.0
    rate_per_min   client-side cap on requests per minute across all workers, default none (Jev: 1200)
    workers        parallel requests, default 1 (results keep the request order)
    extra_headers  optional mapping of additional headers
    extra_body     optional mapping merged into the request body (e.g. a server-side temperature switch)
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from backends import LABELS

QID = "q"
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504, 529}


class _RateLimiter:
    """Spaces request starts at least 60/rate_per_min seconds apart, across threads."""

    def __init__(self, rate_per_min):
        self.interval = 60.0 / rate_per_min if rate_per_min else 0.0
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.interval
        if start > now:
            time.sleep(start - now)


def build_body(model, req, extra_body=None):
    labels = LABELS[: len(req["options"])]
    body = {
        "model": model,
        "state": req["item"],
        "questions": {QID: {"type": "choice", "instructions": req["question"],
                            "criteria": dict(zip(labels, req["options"]))}},
    }
    if extra_body:
        body.update(extra_body)
    return body


def parse_answer(payload, options):
    """Map a System One response to (probs by position, missing_mass, flagged, answer).

    Probability keys are matched in this order: the option label (A, B, ...), the zero-based index ("0", "1"),
    the option text. Keys that match nothing are ignored. If some options get no probability, they share the
    leftover mass evenly and the item is flagged; if the matched mass is zero, the item is flagged with a
    uniform distribution. Otherwise probabilities are renormalised to sum to 1.
    """
    if isinstance(payload, dict) and "answers" not in payload and isinstance(payload.get("result"), dict):
        payload = payload["result"]  # Cloudflare Workers AI envelope
    try:
        answer = payload["answers"][QID]
        raw_probs = answer["probabilities"]
    except (KeyError, TypeError) as e:
        raise ValueError(f"unexpected System One response (no answers/{QID}/probabilities): {str(payload)[:300]}") from e
    n = len(options)
    labels = LABELS[:n]
    found = {}
    for key, value in raw_probs.items():
        k = str(key).strip()
        if k in labels:
            pos = labels.index(k)
        elif k.isdigit() and int(k) < n:
            pos = int(k)
        elif k in options:
            pos = options.index(k)
        else:
            continue
        found[pos] = found.get(pos, 0.0) + float(value)
    total = sum(found.values())
    if total <= 0:
        return [1.0 / n] * n, 1.0, True, answer
    absent = [i for i in range(n) if i not in found]
    missing_mass = max(0.0, 1.0 - total)
    if absent:
        share = missing_mass / len(absent)
        return [found.get(i, share) for i in range(n)], missing_mass, True, answer
    return [found[i] / total for i in range(n)], missing_mass, False, answer


class SystemOneBackend:
    def __init__(self, cfg):
        self.url = cfg["url"]
        self.model = cfg["model"]
        self.timeout = cfg.get("timeout_s", 60)
        self.max_retries = cfg.get("max_retries", 6)
        self.backoff = cfg.get("backoff_s", 1.0)
        self.workers = max(1, int(cfg.get("workers", 1)))
        self.extra_body = cfg.get("extra_body")
        self.limiter = _RateLimiter(cfg.get("rate_per_min"))
        self.headers = {"content-type": "application/json", **(cfg.get("extra_headers") or {})}
        env = cfg.get("api_key_env")
        if env:
            key = os.environ.get(env)
            if not key:
                raise SystemExit(f"environment variable {env} is not set")
            self.headers["authorization"] = f"Bearer {key}"

    def _post(self, body):
        data = json.dumps(body).encode()
        delay = self.backoff
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            http = urllib.request.Request(self.url, data=data, headers=self.headers, method="POST")
            try:
                with urllib.request.urlopen(http, timeout=self.timeout) as resp:
                    return json.loads(resp.read()), resp.headers.get("x-typesafe-request-id")
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUS or attempt == self.max_retries:
                    raise RuntimeError(f"HTTP {e.code} from {self.url}: {e.read()[:300]!r}") from e
                retry_after = e.headers.get("retry-after")
                wait = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else delay
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"request to {self.url} failed after {attempt + 1} attempts: {e}") from e
                wait = delay
            time.sleep(min(wait, 60.0))
            delay = min(delay * 2, 60.0)

    def _one(self, req):
        body = build_body(self.model, req, self.extra_body)
        payload, request_id = self._post(body)
        probs, missing_mass, flagged, answer = parse_answer(payload, req["options"])
        env = payload.get("result", payload) if isinstance(payload, dict) else {}
        usage = env.get("usage") or {}
        return {
            "probs": probs, "missing_mass": missing_mass, "flagged": flagged,
            "n_tokens": usage.get("input_tokens"),
            "raw": {"served_model": env.get("model"), "answer": answer, "usage": usage,
                    "server_latency_ms": env.get("latency_ms"),
                    "request_id": request_id},
        }

    def predict(self, requests):
        if self.workers == 1:
            return [self._one(r) for r in requests]
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._one, requests))
