"""System One backend and resume logic, against a local fake server (no network beyond loopback, no GPU)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from backends import BACKENDS
from backends_systemone import SystemOneBackend, build_body, parse_answer

REQ = {"question": "Is it supported?", "item": "Passages ...", "options": ["Yes", "No"]}


def serve(handler_fn):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            status, payload, extra = handler_fn(body, self.headers)
            data = json.dumps(payload).encode()
            self.send_response(status)
            for k, v in extra.items():
                self.send_header(k, v)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1/systemone"


def answer(probs, wrap=False):
    resp = {"model": "m-1", "answers": {"q": {"type": "choice", "choice": "A", "probabilities": probs}},
            "usage": {"input_tokens": 7, "output_tokens": 0}, "latency_ms": 3}
    return {"result": resp} if wrap else resp


def test_build_body_uses_position_labels():
    body = build_body("m", {"question": "Q", "item": "S", "options": ["x", "y", "z"]})
    q = body["questions"]["q"]
    assert body["state"] == "S" and body["model"] == "m"
    assert q == {"type": "choice", "instructions": "Q", "criteria": {"A": "x", "B": "y", "C": "z"}}


def test_parse_by_label_index_and_text_and_renormalises():
    assert parse_answer(answer({"A": 0.3, "B": 0.6}), ["a", "b"])[0] == pytest.approx([1 / 3, 2 / 3])
    assert parse_answer(answer({"1": 0.8, "0": 0.2}), ["a", "b"])[0] == pytest.approx([0.2, 0.8])
    assert parse_answer(answer({"b": 0.9, "a": 0.1}), ["a", "b"])[0] == pytest.approx([0.1, 0.9])
    probs, miss, flagged, _ = parse_answer(answer({"A": 0.5, "B": 0.5}, wrap=True), ["a", "b"])
    assert probs == pytest.approx([0.5, 0.5]) and not flagged


def test_parse_flags_missing_options_and_bad_payload():
    probs, miss, flagged, _ = parse_answer(answer({"A": 0.6}), ["a", "b", "c"])
    assert flagged and miss == pytest.approx(0.4) and probs == pytest.approx([0.6, 0.2, 0.2])
    probs, miss, flagged, _ = parse_answer(answer({"zzz": 1.0}), ["a", "b"])
    assert flagged and probs == [0.5, 0.5]
    with pytest.raises(ValueError):
        parse_answer({"nope": 1}, ["a", "b"])


def test_predict_end_to_end_bearer_and_raw(monkeypatch):
    seen = {}

    def h(body, headers):
        seen["auth"] = headers.get("authorization")
        seen["body"] = body
        return 200, answer({"A": 0.25, "B": 0.75}), {"x-typesafe-request-id": "r1"}

    srv, url = serve(h)
    monkeypatch.setenv("S1_KEY", "secret")
    b = BACKENDS["systemone"]({"url": url, "model": "m", "api_key_env": "S1_KEY"})
    out = b.predict([REQ, REQ])
    srv.shutdown()
    assert seen["auth"] == "Bearer secret" and seen["body"]["questions"]["q"]["criteria"] == {"A": "Yes", "B": "No"}
    assert out[0]["probs"] == pytest.approx([0.25, 0.75]) and not out[0]["flagged"]
    assert out[0]["n_tokens"] == 7 and out[0]["raw"]["served_model"] == "m-1" and out[0]["raw"]["request_id"] == "r1"


def test_missing_key_env_exits(monkeypatch):
    monkeypatch.delenv("S1_KEY", raising=False)
    with pytest.raises(SystemExit):
        SystemOneBackend({"url": "http://x", "model": "m", "api_key_env": "S1_KEY"})


def test_retries_on_429_then_succeeds():
    calls = {"n": 0}

    def h(body, headers):
        calls["n"] += 1
        if calls["n"] < 3:
            return 429, {"error": "slow down"}, {"retry-after": "0"}
        return 200, answer({"A": 0.5, "B": 0.5}), {}

    srv, url = serve(h)
    out = SystemOneBackend({"url": url, "model": "m", "backoff_s": 0.01}).predict([REQ])
    srv.shutdown()
    assert calls["n"] == 3 and out[0]["probs"] == pytest.approx([0.5, 0.5])


def test_gives_up_on_400_and_after_max_retries():
    srv, url = serve(lambda b, h: (400, {"error": "bad"}, {}))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        SystemOneBackend({"url": url, "model": "m"}).predict([REQ])
    srv.shutdown()
    srv, url = serve(lambda b, h: (503, {"error": "down"}, {}))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        SystemOneBackend({"url": url, "model": "m", "max_retries": 2, "backoff_s": 0.01}).predict([REQ])
    srv.shutdown()


def test_parallel_workers_keep_request_order():
    def h(body, headers):
        n = int(body["state"])
        return 200, answer({"A": 1.0 - n / 10, "B": n / 10}), {}

    srv, url = serve(h)
    reqs = [{**REQ, "item": str(n)} for n in range(8)]
    out = SystemOneBackend({"url": url, "model": "m", "workers": 4}).predict(reqs)
    srv.shutdown()
    assert [round(o["probs"][1] * 10) for o in out] == list(range(8))


def _run_grid(tmp_path, monkeypatch, url, resume, stop_after=None):
    """Run run_grid.main on a tiny synthetic task A split inside tmp_path."""
    import common
    import run_grid

    root = tmp_path
    (root / "data" / "task_a").mkdir(parents=True, exist_ok=True)
    (root / "prompts" / "task_a").mkdir(parents=True, exist_ok=True)
    items = [{"item_id": f"i{n}", "group_id": f"g{n}", "label": "supported", "question": "q", "context": "c",
              "response": "r"} for n in range(3)]
    common.write_jsonl(root / "data" / "task_a" / "dev.jsonl", items)
    (root / "prompts" / "task_a" / "paraphrases.yaml").write_text('P0: "Q0"\nP1: "Q1"\n')
    (root / "prompts" / "task_a" / "options.yaml").write_text(
        '- {id: hallucinated, text: "Yes"}\n- {id: supported, text: "No"}\n')
    (root / "prompts" / "task_a" / "item_template.txt").write_text("{question}|{context}|{response}")
    cfgp = root / "run.yaml"
    cfgp.write_text(json.dumps({"model": "fake", "backend": "systemone", "task": "A", "split": "dev",
                                "batch_size": 2, "resume": resume,
                                "url": url, "model_name_unused": 1}))
    # the run config doubles as backend config when no endpoint is given; backend needs "model" = served name
    monkeypatch.setattr(run_grid, "ROOT", root)
    monkeypatch.setattr("sys.argv", ["run_grid", "--config", str(cfgp)])
    run_grid.main()
    return root / "results" / "predictions" / "fake" / "task_a_dev.jsonl"


def test_run_grid_writes_incrementally_and_resumes(tmp_path, monkeypatch):
    import common

    calls = {"n": 0}

    def h(body, headers):
        calls["n"] += 1
        return 200, answer({"A": 0.7, "B": 0.3}), {}

    srv, url = serve(h)
    path = _run_grid(tmp_path, monkeypatch, url, resume=False)
    rows = common.read_jsonl(path)
    assert len(rows) == 3 * 2 * 2 and calls["n"] == 12  # 3 items x 2 paraphrases x 2 orders
    first = calls["n"]
    # simulate a crash: drop all rows of one condition and half of another, then resume
    keep = [r for r in rows if (r["paraphrase_id"], r["order_id"]) in {("P0", "O0"), ("P0", "O1")}]
    partial = [r for r in rows if (r["paraphrase_id"], r["order_id"]) == ("P1", "O0")][:1]
    common.write_jsonl(path, keep + partial)
    raw = tmp_path / "results" / "raw" / "fake" / "task_a_dev.jsonl"
    common.write_jsonl(raw, [{"item_id": r["item_id"], "paraphrase_id": r["paraphrase_id"],
                              "order_id": r["order_id"], "raw": None} for r in keep + partial])
    _run_grid(tmp_path, monkeypatch, url, resume=True)
    srv.shutdown()
    rows2 = common.read_jsonl(path)
    keys = [(r["item_id"], r["paraphrase_id"], r["order_id"]) for r in rows2]
    assert len(keys) == len(set(keys)) == 12                  # complete, no duplicates
    assert calls["n"] - first == 6                             # only the two unfinished conditions were redone
    assert len(common.read_jsonl(raw)) == 12
