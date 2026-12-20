"""Unit tests for pilot additions: D1Backend, run_grid subsample/guard/tag, metrics, calibrate, pilot_analysis."""

import csv
import json
import math

import numpy as np
import pytest

import calibrate
import common
import metrics
import pilot_analysis
import run_grid
from backends import D1Backend


class _FakeD1Model:
    """Tiny deterministic fake implementing system_one_batch without any download."""

    def system_one_batch(self, batch):
        out = []
        for state, questions in batch:
            q = questions["q"]
            n_opts = len(q["criteria"])
            labels = list(q["criteria"].keys())
            # Deterministic logits depending only on the single item's state and instructions
            base = (sum(ord(c) for c in state + q["instructions"]) % 10) / 10.0
            raw = [math.exp(base * (i + 1)) for i in range(n_opts)]
            s = sum(raw)
            probs = {lab: v / s for lab, v in zip(labels, raw)}
            out.append({
                "answers": {"q": {"type": "choice", "choice": labels[0], "probabilities": probs}},
                "usage": {"input_tokens": len(state.split()), "output_tokens": 0},
            })
        return out


def test_d1_backend_batch_invariance():
    backend = D1Backend({"model": "d1-2b"}, model=_FakeD1Model())
    assert backend.model_id == D1Backend.DEFAULT_MODEL
    req1 = {"question": "Q1", "item": "alpha beta", "options": ["Yes", "No"]}
    req2 = {"question": "Q2", "item": "gamma delta epsilon", "options": ["Yes", "No"]}

    solo = backend.predict([req1])[0]
    batched = backend.predict([req1, req2])[0]
    assert solo["probs"] == pytest.approx(batched["probs"], rel=0, abs=1e-12)
    assert not solo["flagged"] and solo["missing_mass"] == pytest.approx(0.0)
    assert solo["n_tokens"] == 2
    assert "revision" in solo["raw"]


def test_subsample_is_deterministic_and_group_complete():
    items = [
        {"item_id": f"i{g}-{k}", "group_id": f"g{g}", "label": "supported"}
        for g in range(20)
        for k in range(3)
    ]
    a, ng_a = run_grid.subsample_by_group(items, 10, seed=42)
    b, ng_b = run_grid.subsample_by_group(items, 10, seed=42)
    assert a == b and ng_a == ng_b
    assert len(a) >= 10
    # Every selected group must be complete (all 3 items present)
    chosen_groups = {it["group_id"] for it in a}
    assert len(chosen_groups) == ng_a
    assert len(a) == 3 * ng_a


def test_pilot_refuses_non_dev_split(tmp_path, monkeypatch):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text(json.dumps({"pilot": True, "model": "m", "backend": "d1", "task": "A", "split": "test"}))
    monkeypatch.setattr("sys.argv", ["run_grid", "--config", str(cfg)])
    with pytest.raises(SystemExit, match="pilot mode refuses"):
        run_grid.main()


def test_run_grid_tag_and_subsample_meta(tmp_path, monkeypatch):
    root = tmp_path
    (root / "data" / "task_a").mkdir(parents=True)
    (root / "prompts" / "task_a").mkdir(parents=True)
    items = [
        {"item_id": f"i{g}-{k}", "group_id": f"g{g}", "label": "supported",
         "question": "q", "context": "c", "response": "r"}
        for g in range(6) for k in range(2)
    ]
    common.write_jsonl(root / "data" / "task_a" / "dev.jsonl", items)
    (root / "prompts" / "task_a" / "paraphrases.yaml").write_text('P0: "Q0"\n')
    (root / "prompts" / "task_a" / "options.yaml").write_text(
        '- {id: hallucinated, text: "Yes"}\n- {id: supported, text: "No"}\n'
    )
    (root / "prompts" / "task_a" / "item_template.txt").write_text("{question}|{context}|{response}")

    class _FakeSysOne:
        def __init__(self, cfg): pass
        def predict(self, reqs):
            return [{"probs": [0.3, 0.7], "missing_mass": 0.0, "flagged": False, "raw": {}} for _ in reqs]

    monkeypatch.setitem(run_grid.BACKENDS, "systemone", _FakeSysOne)
    monkeypatch.setattr(run_grid, "ROOT", root)
    cfgp = root / "pilot_rep.yaml"
    cfgp.write_text(json.dumps({
        "pilot": True, "model": "m", "backend": "systemone", "task": "A", "split": "dev",
        "subsample": {"n": 5, "purpose": "pilot_subsample"},
        "paraphrases": ["P0"], "orders": ["O0"], "tag": "repeat1", "repeat_index": 1, "resume": True,
    }))
    monkeypatch.setattr("sys.argv", ["run_grid", "--config", str(cfgp)])
    run_grid.main()

    pred_path = root / "results" / "predictions" / "m" / "task_a_dev_repeat1.jsonl"
    meta_path = root / "results" / "predictions" / "m" / "task_a_dev_repeat1.meta.json"
    assert pred_path.exists() and meta_path.exists()
    rows = common.read_jsonl(pred_path)
    assert all(r["repeat_index"] == 1 for r in rows)
    meta = json.loads(meta_path.read_text())
    assert len(meta["subsample_item_ids"]) == len(rows) and meta["subsample_n_groups"] >= 3


def test_metrics_known_values():
    # Binary and multiclass brier
    assert metrics.brier([0.8, 0.2], 0) == pytest.approx(0.04 + 0.04)
    assert metrics.brier([0.7, 0.2, 0.1], 0) == pytest.approx(0.09 + 0.04 + 0.01)

    # Log loss handles exact zero via eps clipping
    ll_6 = metrics.log_loss([0.0, 1.0], 0, eps=1e-6)
    ll_12 = metrics.log_loss([0.0, 1.0], 0, eps=1e-12)
    assert math.isfinite(ll_6) and ll_12 > ll_6

    # JSD base 2
    assert metrics.jsd([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-9)
    assert metrics.jsd([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0, abs=1e-9)

    # Argmax flip & signed drift
    assert metrics.argmax_flip([0.6, 0.4], [0.4, 0.6]) == 1
    assert metrics.signed_drift([0.3, 0.7], [0.5, 0.5]) == pytest.approx(0.2)

    # ECE on well-calibrated vs overconfident
    rng = np.random.default_rng(0)
    p_pos = rng.uniform(0.55, 0.95, size=500)
    y = (rng.uniform(size=500) >= p_pos).astype(int)  # 0 with prob p_pos
    probs = np.column_stack([p_pos, 1.0 - p_pos])
    assert metrics.ece(probs, y, n_bins=10) < 0.08

    # Cluster bootstrap
    vals = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    grps = np.array(["a", "a", "b", "b", "c", "c"])
    pt, lo, hi = metrics.cluster_bootstrap(vals, grps, np.mean, n_boot=200, seed=7)
    assert lo <= pt <= hi


def test_calibrators_temperature_platt_isotonic():
    rng = np.random.default_rng(123)
    n = 1500
    true_logits = rng.normal(0, 1.5, size=n)
    p_true = 1.0 / (1.0 + np.exp(-true_logits))
    y = (rng.uniform(size=n) >= p_true).astype(int)  # class 0 is positive

    # Uncalibrated model is overconfident by factor T_true = 2.5
    t_true = 2.5
    p_over = 1.0 / (1.0 + np.exp(-true_logits * t_true))
    probs = np.column_stack([p_over, 1.0 - p_over])

    t_params = calibrate.fit("temperature", probs, y)
    assert t_params["temperature"] == pytest.approx(t_true, rel=0.15)
    p_t = calibrate.apply(t_params, probs)
    assert np.allclose(p_t.sum(axis=1), 1.0)

    p_params = calibrate.fit("platt", probs, y)
    p_pl = calibrate.apply(p_params, probs)
    assert np.allclose(p_pl.sum(axis=1), 1.0)
    assert np.mean(metrics.log_loss(p_pl, y)) < np.mean(metrics.log_loss(probs, y))

    i_params = calibrate.fit("isotonic", probs, y)
    grid = np.column_stack([np.linspace(0.05, 0.95, 20), 1.0 - np.linspace(0.05, 0.95, 20)])
    p_iso = calibrate.apply(i_params, grid)
    assert np.allclose(p_iso.sum(axis=1), 1.0)
    assert np.all(np.diff(p_iso[:, 0]) >= -1e-12)

    with pytest.raises(ValueError):
        calibrate.fit("platt", np.full((10, 3), 1 / 3), np.zeros(10, dtype=int))


def _make_synthetic_predictions(tmp_path, p1_temp=2.0):
    rng = np.random.default_rng(99)
    pred_dir = tmp_path / "results" / "predictions" / "fake"
    pred_dir.mkdir(parents=True)
    # Copy protocol so load_cost_grid works inside tmp_path
    docs_dir = tmp_path / "DOCS"
    docs_dir.mkdir(parents=True)
    (docs_dir / "03_experiment_protocol.md").write_text(
        "c_false_block = 1; c_miss ∈ {2, 5, 10, 25}; c_review ∈ {0.1, 0.25, 0.5}.\n"
    )
    rows, rep_rows = [], []
    n_groups = 30
    for g in range(n_groups):
        for k in range(2):
            iid = f"A-{g}-{k}"
            gid = f"G-{g}"
            z = rng.normal(0, 1.5)
            p_true = 1.0 / (1.0 + np.exp(-z))
            label = "hallucinated" if rng.uniform() < p_true else "supported"
            for pid, temp in (("P0", 1.0), ("P1", p1_temp)):
                p_shown = 1.0 / (1.0 + np.exp(-z * temp))
                for oid, order in (("O0", [0, 1]), ("O1", [1, 0])):
                    row = {
                        "item_id": iid, "group_id": gid, "paraphrase_id": pid, "order_id": oid,
                        "repeat_index": 0, "model": "fake", "task": "A", "split": "dev",
                        "option_order": order, "option_ids": ["hallucinated", "supported"],
                        "probs_by_original_option": [float(p_shown), float(1.0 - p_shown)],
                        "top_option": "hallucinated" if p_shown >= 0.5 else "supported",
                        "margin": abs(2 * p_shown - 1), "label": label,
                        "missing_mass": 0.0, "flagged": False,
                    }
                    rows.append(row)
                    if pid == "P0" and oid == "O0":
                        rep_rows.append({**row, "repeat_index": 1})
    common.write_jsonl(pred_dir / "task_a_dev.jsonl", rows)
    common.write_jsonl(pred_dir / "task_a_dev_repeat1.jsonl", rep_rows)


def test_pilot_analysis_transfer_and_null_case(tmp_path):
    # Case 1: P1 overconfident (T=2.5) while P0 is calibrated (T=1.0) -> positive transfer gap
    d1 = tmp_path / "shifted"
    _make_synthetic_predictions(d1, p1_temp=2.5)
    out1 = pilot_analysis.run_pilot_analysis("fake", "A", root=d1)
    assert (out1 / "report.md").exists()
    assert "not a hypothesis test" in (out1 / "report.md").read_text()
    with open(out1 / "transfer_matrix.csv") as f:
        mat = list(csv.DictReader(f))
    p0_to_p1 = [r for r in mat if r["pool"] == "all_orders" and r["calibrator"] == "temperature"
                and r["train_p"] == "P0" and r["test_p"] == "P1"][0]
    assert float(p0_to_p1["gap_brier"]) > 0.0

    # Case 2: null case with identical wordings -> transfer gap ~ 0
    d2 = tmp_path / "null"
    _make_synthetic_predictions(d2, p1_temp=1.0)
    out2 = pilot_analysis.run_pilot_analysis("fake", "A", root=d2)
    with open(out2 / "transfer_summary.csv") as f:
        summ = list(csv.DictReader(f))
    t_row = [r for r in summ if r["pool"] == "all_orders" and r["calibrator"] == "temperature"][0]
    assert abs(float(t_row["mean_gap_brier"])) < 1e-4
