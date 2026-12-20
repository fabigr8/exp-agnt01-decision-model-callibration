"""Pilot analysis on dev predictions only (reads results/predictions/<model>/task_<x>_dev*.jsonl).

Usage: python src/pilot_analysis.py --model <name> --task <A|B>
Outputs CSV tables and report.md under results/pilot/<model>/task_<x>/.
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from calibrate import apply as cal_apply
from calibrate import fit as cal_fit
from common import ROOT, derive_seed, read_jsonl
from metrics import argmax_flip, brier, cluster_bootstrap, ece, jsd, log_loss, signed_drift


def _write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_cost_grid(protocol_path=None):
    """Read the illustrative cost grid from DOCS/03_experiment_protocol.md section 9."""
    path = Path(protocol_path) if protocol_path else ROOT / "DOCS" / "03_experiment_protocol.md"
    text = path.read_text()
    m_fb = re.search(r"c_false_block\s*=\s*([0-9.]+)", text)
    m_miss = re.search(r"c_miss\s*∈\s*\{([^}]+)\}", text)
    m_rev = re.search(r"c_review\s*∈\s*\{([^}]+)\}", text)
    if not (m_fb and m_miss and m_rev):
        raise ValueError(f"could not parse cost grid from {path}")
    c_fb = float(m_fb.group(1))
    c_miss_vals = [float(x.strip()) for x in m_miss.group(1).split(",")]
    c_rev_vals = [float(x.strip()) for x in m_rev.group(1).split(",")]
    cells = []
    for cm in c_miss_vals:
        for cr in c_rev_vals:
            lo = cr / cm
            hi = 1.0 - cr / c_fb
            cells.append({"c_false_block": c_fb, "c_miss": cm, "c_review": cr, "lo": lo, "hi": hi})
    return cells


def _three_way_decision(p_pos, lo, hi, c_fb, c_miss):
    if lo >= hi:
        cut = c_fb / (c_miss + c_fb)
        return np.where(p_pos >= cut, 2, 0)
    return np.where(p_pos < lo, 0, np.where(p_pos > hi, 2, 1))


def load_pilot_predictions(pred_dir, task):
    """Load task_<x>_dev*.jsonl from pred_dir. Refuses non-dev splits."""
    prefix = f"task_{task.lower()}_dev"
    files = sorted(pred_dir.glob(f"{prefix}*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no dev prediction files matching {prefix}*.jsonl in {pred_dir}")
    main_rows, repeat_rows = [], []
    for fp in files:
        rows = read_jsonl(fp)
        for r in rows:
            if r.get("split") != "dev":
                raise SystemExit(f"pilot_analysis refuses non-dev split {r.get('split')!r} in {fp}")
        if "repeat" in fp.stem or (rows and int(rows[0].get("repeat_index", 0)) != 0):
            repeat_rows.extend(rows)
        else:
            main_rows.extend(rows)
    return main_rows, repeat_rows


def _validate_rows(rows):
    valid, exclusions = [], []
    by_cond = {}
    for r in rows:
        key = (r["paraphrase_id"], r["order_id"], int(r.get("repeat_index", 0)))
        by_cond.setdefault(key, []).append(r)

    for (p_id, o_id, rep), grp in sorted(by_cond.items()):
        n_rows = len(grp)
        n_parse_fail = 0
        n_flagged = 0
        miss_vals = []
        n_dropped = 0
        for r in grp:
            probs = r.get("probs_by_original_option")
            opt_ids = r.get("option_ids") or []
            bad = (
                not isinstance(probs, list)
                or len(probs) != len(opt_ids)
                or len(probs) == 0
                or not np.all(np.isfinite(probs))
                or sum(probs) <= 0
            )
            if bad:
                n_parse_fail += 1
                n_dropped += 1
            else:
                valid.append(r)
            if r.get("flagged"):
                n_flagged += 1
            if r.get("missing_mass") is not None:
                miss_vals.append(float(r["missing_mass"]))
        exclusions.append({
            "paraphrase_id": p_id,
            "order_id": o_id,
            "repeat_index": rep,
            "n_rows": n_rows,
            "n_parse_failures": n_parse_fail,
            "n_flagged": n_flagged,
            "flagged_rate": n_flagged / n_rows if n_rows else 0.0,
            "mean_missing_mass": float(np.mean(miss_vals)) if miss_vals else 0.0,
            "max_missing_mass": float(np.max(miss_vals)) if miss_vals else 0.0,
            "n_dropped": n_dropped,
        })
    return valid, exclusions


def _label_index_array(rows, option_ids):
    idx_map = {oid: i for i, oid in enumerate(option_ids)}
    return np.array([idx_map[r["label"]] for r in rows], dtype=int)


def _group_folds(group_ids, k, seed):
    unique = sorted(set(group_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique))
    folds = {}
    for pos, idx in enumerate(perm):
        folds[unique[idx]] = pos % k
    return folds


def compute_descriptive(valid_rows, option_ids):
    by_cond = {}
    for r in valid_rows:
        by_cond.setdefault((r["paraphrase_id"], r["order_id"]), []).append(r)

    desc_rows = []
    for (p_id, o_id), grp in sorted(by_cond.items()):
        probs = np.array([r["probs_by_original_option"] for r in grp], dtype=float)
        y = _label_index_array(grp, option_ids)
        preds = np.argmax(probs, axis=1)
        row = {
            "paraphrase_id": p_id,
            "order_id": o_id,
            "n_items": len(grp),
            "accuracy": float(np.mean(preds == y)),
            "brier": float(np.mean(brier(probs, y))),
            "log_loss_1e6": float(np.mean(log_loss(probs, y, eps=1e-6))),
            "log_loss_1e3": float(np.mean(log_loss(probs, y, eps=1e-3))),
            "log_loss_1e12": float(np.mean(log_loss(probs, y, eps=1e-12))),
            "ece": float(ece(probs, y, n_bins=15)),
            "mean_confidence": float(np.mean(np.max(probs, axis=1))),
        }
        for k_idx, oid in enumerate(option_ids):
            row[f"pred_share_{oid}"] = float(np.mean(preds == k_idx))
        desc_rows.append(row)
    return desc_rows


def compute_paraphrase_spread(valid_rows, option_ids, seed):
    """Spread (max - min across paraphrases) of Brier, log loss, accuracy with cluster-bootstrap CIs."""
    p_ids = sorted({r["paraphrase_id"] for r in valid_rows})
    o_ids = sorted({r["order_id"] for r in valid_rows})
    spread_rows = []
    for scope_name, o_filter in [("pooled", None)] + [(o, o) for o in o_ids]:
        sub = [r for r in valid_rows if o_filter is None or r["order_id"] == o_filter]
        # Build per-(item, order) complete records across all paraphrases
        by_io = {}
        for r in sub:
            by_io.setdefault((r["item_id"], r["order_id"]), {})[r["paraphrase_id"]] = r
        complete = [v for v in by_io.values() if len(v) == len(p_ids)]
        if not complete or len(p_ids) < 2:
            continue
        groups = np.array([c[p_ids[0]]["group_id"] for c in complete])
        for metric_name in ("brier", "log_loss_1e6", "accuracy"):
            mat = np.zeros((len(complete), len(p_ids)), dtype=float)
            for j, pid in enumerate(p_ids):
                rows_p = [c[pid] for c in complete]
                probs = np.array([r["probs_by_original_option"] for r in rows_p], dtype=float)
                y = _label_index_array(rows_p, option_ids)
                if metric_name == "brier":
                    mat[:, j] = brier(probs, y)
                elif metric_name == "log_loss_1e6":
                    mat[:, j] = log_loss(probs, y, eps=1e-6)
                else:
                    mat[:, j] = (np.argmax(probs, axis=1) == y).astype(float)
            unique_g = np.unique(groups)
            buckets = [mat[groups == g] for g in unique_g]

            def _spread(m):
                means = np.mean(m, axis=0)
                return float(np.max(means) - np.min(means))

            point = _spread(mat)
            rng = np.random.default_rng(seed)
            boots = np.empty(1000, dtype=float)
            for b in range(1000):
                idx = rng.integers(0, len(buckets), size=len(buckets))
                boots[b] = _spread(np.vstack([buckets[i] for i in idx]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            spread_rows.append({
                "scope": scope_name,
                "metric": metric_name,
                "spread": point,
                "ci_low": float(lo),
                "ci_high": float(hi),
            })
    return spread_rows


def compute_consistency(valid_rows, task, option_ids, cost_cells=None):
    by_item = {}
    for r in valid_rows:
        by_item.setdefault(r["item_id"], []).append(r)

    # Canonical P0 x O0 and consensus per item
    canon = {}
    consensus = {}
    for iid, rows in by_item.items():
        for r in rows:
            if r["paraphrase_id"] == "P0" and r["order_id"] == "O0":
                canon[iid] = np.array(r["probs_by_original_option"], dtype=float)
        probs_mat = np.array([r["probs_by_original_option"] for r in rows], dtype=float)
        votes = np.argmax(probs_mat, axis=1)
        counts = np.bincount(votes, minlength=len(option_ids))
        max_c = np.max(counts)
        tied = np.where(counts == max_c)[0]
        mean_p = np.mean(probs_mat, axis=0)
        best = tied[int(np.argmax(mean_p[tied]))]
        cons_vec = np.zeros(len(option_ids), dtype=float)
        cons_vec[best] = 1.0
        consensus[iid] = (best, mean_p)

    by_cond = {}
    for r in valid_rows:
        by_cond.setdefault((r["paraphrase_id"], r["order_id"]), []).append(r)

    rows_out = []
    for (p_id, o_id), grp in sorted(by_cond.items()):
        matched_c = [r for r in grp if r["item_id"] in canon]
        if matched_c:
            pa = np.array([canon[r["item_id"]] for r in matched_c], dtype=float)
            pb = np.array([r["probs_by_original_option"] for r in matched_c], dtype=float)
            flip_canon = float(np.mean(argmax_flip(pa, pb)))
            jsd_canon = float(np.mean(jsd(pa, pb)))
            if task.upper() == "A" and cost_cells:
                thresh_flips = []
                for c in cost_cells:
                    da = _three_way_decision(pa[:, 0], c["lo"], c["hi"], c["c_false_block"], c["c_miss"])
                    db = _three_way_decision(pb[:, 0], c["lo"], c["hi"], c["c_false_block"], c["c_miss"])
                    thresh_flips.append(float(np.mean(da != db)))
                thresh_flip_canon = float(np.mean(thresh_flips))
            else:
                thresh_flip_canon = float("nan")
        else:
            flip_canon = jsd_canon = thresh_flip_canon = float("nan")

        pb_all = np.array([r["probs_by_original_option"] for r in grp], dtype=float)
        cons_preds = np.array([consensus[r["item_id"]][0] for r in grp], dtype=int)
        cons_probs = np.array([consensus[r["item_id"]][1] for r in grp], dtype=float)
        flip_cons = float(np.mean(np.argmax(pb_all, axis=1) != cons_preds))
        jsd_cons = float(np.mean(jsd(pb_all, cons_probs)))

        rows_out.append({
            "paraphrase_id": p_id,
            "order_id": o_id,
            "flip_vs_canon": flip_canon,
            "thresh_flip_vs_canon": thresh_flip_canon,
            "jsd_vs_canon": jsd_canon,
            "flip_vs_consensus": flip_cons,
            "jsd_vs_consensus": jsd_cons,
        })

    # Order effect for task A: signed drift O1 - O0
    drift_rows = []
    if task.upper() == "A":
        by_pi = {}
        for r in valid_rows:
            by_pi.setdefault((r["paraphrase_id"], r["item_id"]), {})[r["order_id"]] = r
        by_p = {}
        for (p_id, _), od in by_pi.items():
            if "O0" in od and "O1" in od:
                by_p.setdefault(p_id, []).append((od["O0"], od["O1"]))
        for p_id, pairs in sorted(by_p.items()):
            p0 = np.array([a["probs_by_original_option"] for a, _ in pairs], dtype=float)
            p1 = np.array([b["probs_by_original_option"] for _, b in pairs], dtype=float)
            drift_rows.append({"paraphrase_id": p_id, "signed_drift_o1_minus_o0": float(np.mean(signed_drift(p0, p1)))})
    return rows_out, drift_rows


def compute_noise_floor(valid_main, valid_repeat, option_ids):
    main_p0o0 = {r["item_id"]: r for r in valid_main if r["paraphrase_id"] == "P0" and r["order_id"] == "O0"}
    rep_p0o0 = {r["item_id"]: r for r in valid_repeat if r["paraphrase_id"] == "P0" and r["order_id"] == "O0"}
    common_ids = sorted(set(main_p0o0) & set(rep_p0o0))
    if not common_ids:
        return []
    pa = np.array([main_p0o0[i]["probs_by_original_option"] for i in common_ids], dtype=float)
    pb = np.array([rep_p0o0[i]["probs_by_original_option"] for i in common_ids], dtype=float)
    y = _label_index_array([main_p0o0[i] for i in common_ids], option_ids)
    ba = brier(pa, y)
    bb = brier(pb, y)
    return [{
        "n_matched_items": len(common_ids),
        "argmax_flip_rate": float(np.mean(argmax_flip(pa, pb))),
        "mean_abs_prob_diff": float(np.mean(np.abs(pa - pb))),
        "max_abs_prob_diff": float(np.max(np.abs(pa - pb))),
        "mean_brier_diff": float(np.mean(np.abs(ba - bb))),
        "abs_mean_brier_diff": float(abs(np.mean(ba) - np.mean(bb))),
        "bit_for_bit_identical": bool(np.array_equal(pa, pb)),
    }]


def compute_transfer(valid_rows, task, option_ids, n_folds=5):
    kinds = ["temperature", "platt", "isotonic"] if task.upper() == "A" else ["temperature"]
    p_ids = sorted({r["paraphrase_id"] for r in valid_rows})
    all_groups = sorted({r["group_id"] for r in valid_rows})
    k_folds = min(n_folds, len(all_groups))
    folds = _group_folds(all_groups, k_folds, derive_seed(task, "pilot_folds"))

    matrix_rows, summary_rows, loo_rows = [], [], []
    for pool_mode in ("all_orders", "O0_only"):
        sub = valid_rows if pool_mode == "all_orders" else [r for r in valid_rows if r["order_id"] == "O0"]
        if not sub:
            continue
        by_p = {p: [r for r in sub if r["paraphrase_id"] == p] for p in p_ids}

        for kind in kinds:
            # Per-target raw scores
            raw_brier, raw_ll = {}, {}
            for pj in p_ids:
                pj_rows = by_p[pj]
                probs_j = np.array([r["probs_by_original_option"] for r in pj_rows], dtype=float)
                y_j = _label_index_array(pj_rows, option_ids)
                raw_brier[pj] = brier(probs_j, y_j)
                raw_ll[pj] = log_loss(probs_j, y_j)

            # Out-of-fold transfer[i][j]
            oof_brier, oof_ll, oof_groups = {}, {}, {}
            for pi in p_ids:
                for pj in p_ids:
                    b_list, l_list, g_list = [], [], []
                    for f in range(k_folds):
                        tr_i = [r for r in by_p[pi] if folds[r["group_id"]] != f]
                        te_j = [r for r in by_p[pj] if folds[r["group_id"]] == f]
                        if not tr_i or not te_j:
                            continue
                        p_tr = np.array([r["probs_by_original_option"] for r in tr_i], dtype=float)
                        y_tr = _label_index_array(tr_i, option_ids)
                        params = cal_fit(kind, p_tr, y_tr)
                        p_te = np.array([r["probs_by_original_option"] for r in te_j], dtype=float)
                        y_te = _label_index_array(te_j, option_ids)
                        p_cal = cal_apply(params, p_te)
                        b_list.append(brier(p_cal, y_te))
                        l_list.append(log_loss(p_cal, y_te))
                        g_list.extend([r["group_id"] for r in te_j])
                    if b_list:
                        oof_brier[(pi, pj)] = np.concatenate(b_list)
                        oof_ll[(pi, pj)] = np.concatenate(l_list)
                        oof_groups[(pi, pj)] = np.array(g_list)

            # Collect matrix rows
            off_gaps_b, off_bens_b, off_groups_b = [], [], []
            off_gaps_l, off_bens_l = [], []
            n_off = 0
            worse_b = worse_l = 0
            for pi in p_ids:
                for pj in p_ids:
                    if (pi, pj) not in oof_brier or (pj, pj) not in oof_brier:
                        continue
                    tr_b = float(np.mean(oof_brier[(pi, pj)]))
                    in_b = float(np.mean(oof_brier[(pj, pj)]))
                    rw_b = float(np.mean(raw_brier[pj]))
                    tr_l = float(np.mean(oof_ll[(pi, pj)]))
                    in_l = float(np.mean(oof_ll[(pj, pj)]))
                    rw_l = float(np.mean(raw_ll[pj]))
                    matrix_rows.append({
                        "pool": pool_mode, "calibrator": kind, "train_p": pi, "test_p": pj,
                        "raw_brier": rw_b, "in_wording_brier": in_b, "transfer_brier": tr_b,
                        "gap_brier": tr_b - in_b, "benefit_brier": rw_b - tr_b,
                        "raw_log_loss": rw_l, "in_wording_log_loss": in_l, "transfer_log_loss": tr_l,
                        "gap_log_loss": tr_l - in_l, "benefit_log_loss": rw_l - tr_l,
                    })
                    if pi != pj:
                        n_off += 1
                        if tr_b > rw_b:
                            worse_b += 1
                        if tr_l > rw_l:
                            worse_l += 1
                        off_gaps_b.append(oof_brier[(pi, pj)] - oof_brier[(pj, pj)])
                        off_bens_b.append(raw_brier[pj] - oof_brier[(pi, pj)])
                        off_gaps_l.append(oof_ll[(pi, pj)] - oof_ll[(pj, pj)])
                        off_bens_l.append(raw_ll[pj] - oof_ll[(pi, pj)])
                        off_groups_b.append(oof_groups[(pi, pj)])

            if off_gaps_b:
                gb_all = np.concatenate(off_gaps_b)
                bb_all = np.concatenate(off_bens_b)
                gl_all = np.concatenate(off_gaps_l)
                bl_all = np.concatenate(off_bens_l)
                grp_all = np.concatenate(off_groups_b)
                gb_pt, gb_lo, gb_hi = cluster_bootstrap(gb_all, grp_all, np.mean, seed=derive_seed(task, f"boot_{kind}_{pool_mode}_gb"))
                bb_pt, bb_lo, bb_hi = cluster_bootstrap(bb_all, grp_all, np.mean, seed=derive_seed(task, f"boot_{kind}_{pool_mode}_bb"))
                gl_pt, gl_lo, gl_hi = cluster_bootstrap(gl_all, grp_all, np.mean, seed=derive_seed(task, f"boot_{kind}_{pool_mode}_gl"))
                bl_pt, bl_lo, bl_hi = cluster_bootstrap(bl_all, grp_all, np.mean, seed=derive_seed(task, f"boot_{kind}_{pool_mode}_bl"))
                summary_rows.append({
                    "pool": pool_mode, "calibrator": kind, "n_off_diag": n_off,
                    "worse_than_raw_brier_count": worse_b, "worse_than_raw_brier_share": worse_b / n_off,
                    "worse_than_raw_ll_count": worse_l, "worse_than_raw_ll_share": worse_l / n_off,
                    "mean_gap_brier": gb_pt, "gap_brier_ci_low": gb_lo, "gap_brier_ci_high": gb_hi,
                    "mean_benefit_brier": bb_pt, "benefit_brier_ci_low": bb_lo, "benefit_brier_ci_high": bb_hi,
                    "mean_gap_ll": gl_pt, "gap_ll_ci_low": gl_lo, "gap_ll_ci_high": gl_hi,
                    "mean_benefit_ll": bl_pt, "benefit_ll_ci_low": bl_lo, "benefit_ll_ci_high": bl_hi,
                })

            # Leave-one-wording-out
            if len(p_ids) > 1:
                for pj in p_ids:
                    b_list, l_list = [], []
                    for f in range(k_folds):
                        tr_other = [r for p in p_ids if p != pj for r in by_p[p] if folds[r["group_id"]] != f]
                        te_j = [r for r in by_p[pj] if folds[r["group_id"]] == f]
                        if not tr_other or not te_j:
                            continue
                        p_tr = np.array([r["probs_by_original_option"] for r in tr_other], dtype=float)
                        y_tr = _label_index_array(tr_other, option_ids)
                        params = cal_fit(kind, p_tr, y_tr)
                        p_te = np.array([r["probs_by_original_option"] for r in te_j], dtype=float)
                        y_te = _label_index_array(te_j, option_ids)
                        p_cal = cal_apply(params, p_te)
                        b_list.append(brier(p_cal, y_te))
                        l_list.append(log_loss(p_cal, y_te))
                    if b_list:
                        loo_rows.append({
                            "pool": pool_mode, "calibrator": kind, "test_p": pj,
                            "raw_brier": float(np.mean(raw_brier[pj])),
                            "loo_brier": float(np.mean(np.concatenate(b_list))),
                            "loo_benefit_brier": float(np.mean(raw_brier[pj]) - np.mean(np.concatenate(b_list))),
                            "raw_log_loss": float(np.mean(raw_ll[pj])),
                            "loo_log_loss": float(np.mean(np.concatenate(l_list))),
                            "loo_benefit_ll": float(np.mean(raw_ll[pj]) - np.mean(np.concatenate(l_list))),
                        })
    return matrix_rows, summary_rows, loo_rows


def compute_label_budget(valid_rows, task, option_ids, n_folds=5, n_draws=50):
    kinds = ["temperature", "platt", "isotonic"] if task.upper() == "A" else ["temperature"]
    p_ids = sorted({r["paraphrase_id"] for r in valid_rows})
    if len(p_ids) < 2:
        return []
    all_groups = sorted({r["group_id"] for r in valid_rows})
    k_folds = min(n_folds, len(all_groups))
    folds = _group_folds(all_groups, k_folds, derive_seed(task, "pilot_folds"))

    # Use fold 0 as held-out evaluation fold, folds 1..k-1 as training pool
    tr_by_p = {p: [r for r in valid_rows if r["paraphrase_id"] == p and folds[r["group_id"]] != 0] for p in p_ids}
    te_by_p = {p: [r for r in valid_rows if r["paraphrase_id"] == p and folds[r["group_id"]] == 0] for p in p_ids}
    max_tr = min(len(v) for v in tr_by_p.values())

    budget_rows = []
    for n in (25, 50, 100, 200, 400):
        if n > max_tr:
            continue
        rng = np.random.default_rng(derive_seed(task, f"pilot_learning_curve_n{n}"))
        for kind in kinds:
            draw_benefits_b, draw_benefits_l = [], []
            for _ in range(n_draws):
                for pi in p_ids:
                    tr_rows = tr_by_p[pi]
                    tr_groups = sorted({r["group_id"] for r in tr_rows})
                    by_g = {g: [r for r in tr_rows if r["group_id"] == g] for g in tr_groups}
                    perm = rng.permutation(len(tr_groups))
                    sampled = []
                    for idx in perm:
                        sampled.extend(by_g[tr_groups[idx]])
                        if len(sampled) >= n:
                            break
                    p_tr = np.array([r["probs_by_original_option"] for r in sampled], dtype=float)
                    y_tr = _label_index_array(sampled, option_ids)
                    params = cal_fit(kind, p_tr, y_tr)
                    te_other = [r for pj in p_ids if pj != pi for r in te_by_p[pj]]
                    p_te = np.array([r["probs_by_original_option"] for r in te_other], dtype=float)
                    y_te = _label_index_array(te_other, option_ids)
                    p_cal = cal_apply(params, p_te)
                    draw_benefits_b.append(float(np.mean(brier(p_te, y_te) - brier(p_cal, y_te))))
                    draw_benefits_l.append(float(np.mean(log_loss(p_te, y_te) - log_loss(p_cal, y_te))))
            lo_b, hi_b = np.percentile(draw_benefits_b, [2.5, 97.5])
            lo_l, hi_l = np.percentile(draw_benefits_l, [2.5, 97.5])
            budget_rows.append({
                "n": n, "calibrator": kind, "n_draws": n_draws,
                "mean_benefit_brier": float(np.mean(draw_benefits_b)),
                "benefit_brier_ci_low": float(lo_b), "benefit_brier_ci_high": float(hi_b),
                "mean_benefit_ll": float(np.mean(draw_benefits_l)),
                "benefit_ll_ci_low": float(lo_l), "benefit_ll_ci_high": float(hi_l),
            })
    return budget_rows


def _md_table(rows, cols):
    if not rows:
        return "_No rows._\n"
    header = "| " + " | ".join(cols) + " |\n| " + " | ".join("---" for _ in cols) + " |\n"
    body = ""
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        body += "| " + " | ".join(vals) + " |\n"
    return header + body


def evaluate_go_no_go(exclusions, spread_rows, noise_rows, summary_rows):
    total_rows = sum(r["n_rows"] for r in exclusions)
    total_bad = sum(r["n_parse_failures"] + r["n_flagged"] for r in exclusions)
    bad_rate = total_bad / total_rows if total_rows else 1.0
    pipe_ok = bad_rate <= 0.005

    noise_brier = noise_rows[0]["abs_mean_brier_diff"] if noise_rows else None
    brier_spreads = [r for r in spread_rows if r["scope"] == "pooled" and r["metric"] == "brier"]
    spread_lo = brier_spreads[0]["ci_low"] if brier_spreads else None
    if noise_brier is not None and spread_lo is not None:
        wording_status = "met" if spread_lo > noise_brier else "not met"
    else:
        wording_status = "insufficient data"

    transfer_met = False
    for r in summary_rows:
        if r["gap_brier_ci_low"] > 0 or r["gap_brier_ci_high"] < 0 or r["worse_than_raw_brier_share"] >= 0.20:
            transfer_met = True
    transfer_status = "met" if transfer_met else ("not met" if summary_rows else "insufficient data")

    return {
        "pipeline_status": "met" if pipe_ok else "not met",
        "bad_rate": bad_rate,
        "wording_status": wording_status,
        "spread_ci_low": spread_lo,
        "noise_brier_diff": noise_brier,
        "transfer_status": transfer_status,
        "bit_for_bit_identical": noise_rows[0]["bit_for_bit_identical"] if noise_rows else None,
    }


def run_pilot_analysis(model, task, root=None):
    root = Path(root) if root else ROOT
    pred_dir = root / "results" / "predictions" / model
    out_dir = root / "results" / "pilot" / model / f"task_{task.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    main_rows, repeat_rows = load_pilot_predictions(pred_dir, task)
    valid_main, exclusions = _validate_rows(main_rows)
    valid_rep, rep_excl = _validate_rows(repeat_rows)
    all_excl = exclusions + rep_excl

    option_ids = valid_main[0]["option_ids"]
    cost_cells = load_cost_grid(root / "DOCS" / "03_experiment_protocol.md") if task.upper() == "A" else None

    desc_rows = compute_descriptive(valid_main, option_ids)
    spread_rows = compute_paraphrase_spread(valid_main, option_ids, derive_seed(task, "pilot_spread_boot"))
    cons_rows, drift_rows = compute_consistency(valid_main, task, option_ids, cost_cells=cost_cells)
    noise_rows = compute_noise_floor(valid_main, valid_rep, option_ids)
    matrix_rows, summary_rows, loo_rows = compute_transfer(valid_main, task, option_ids)
    budget_rows = compute_label_budget(valid_main, task, option_ids)

    _write_csv(out_dir / "exclusions.csv", all_excl, list(all_excl[0].keys()))
    _write_csv(out_dir / "descriptive.csv", desc_rows, list(desc_rows[0].keys()))
    if spread_rows:
        _write_csv(out_dir / "paraphrase_spread.csv", spread_rows, list(spread_rows[0].keys()))
    _write_csv(out_dir / "consistency.csv", cons_rows, list(cons_rows[0].keys()))
    if drift_rows:
        _write_csv(out_dir / "order_drift.csv", drift_rows, list(drift_rows[0].keys()))
    if noise_rows:
        _write_csv(out_dir / "noise_floor.csv", noise_rows, list(noise_rows[0].keys()))
    if matrix_rows:
        _write_csv(out_dir / "transfer_matrix.csv", matrix_rows, list(matrix_rows[0].keys()))
    if summary_rows:
        _write_csv(out_dir / "transfer_summary.csv", summary_rows, list(summary_rows[0].keys()))
    if loo_rows:
        _write_csv(out_dir / "leave_one_out.csv", loo_rows, list(loo_rows[0].keys()))
    if budget_rows:
        _write_csv(out_dir / "label_budget.csv", budget_rows, list(budget_rows[0].keys()))

    gng = evaluate_go_no_go(all_excl, spread_rows, noise_rows, summary_rows)
    report = [
        f"# Pilot report: {model} (Task {task.upper()}, dev split)",
        "",
        "Note: The pilot estimates effect sizes and variances. It is not a hypothesis test; no p-values are reported as findings.",
        "",
        "## Go / No-Go Criteria",
        f"- Pipeline (<=0.5% parse failures/flagged): **{gng['pipeline_status']}** (rate={gng['bad_rate']:.4%})",
        f"- Repeat bit-for-bit identical: {gng['bit_for_bit_identical']}",
        f"- Wording matters (Brier spread CI low > repeat Brier diff): **{gng['wording_status']}** (spread_lo={gng['spread_ci_low']}, noise={gng['noise_brier_diff']})",
        f"- Transfer matters (off-diag gap CI excludes 0 or >=20% worse than raw): **{gng['transfer_status']}**",
        "",
        "## 1. Exclusions",
        _md_table(all_excl, ["paraphrase_id", "order_id", "repeat_index", "n_rows", "n_parse_failures", "n_flagged", "mean_missing_mass", "n_dropped"]),
        "## 2. Descriptive (per paraphrase x order)",
        _md_table(desc_rows, ["paraphrase_id", "order_id", "n_items", "accuracy", "brier", "log_loss_1e6", "ece", "mean_confidence"]),
        "## 3. Paraphrase Spread",
        _md_table(spread_rows, ["scope", "metric", "spread", "ci_low", "ci_high"]),
        "## 4. Consistency",
        _md_table(cons_rows, ["paraphrase_id", "order_id", "flip_vs_canon", "thresh_flip_vs_canon", "jsd_vs_canon", "flip_vs_consensus"]),
        "## 5. Noise Floor",
        _md_table(noise_rows, ["n_matched_items", "argmax_flip_rate", "mean_abs_prob_diff", "abs_mean_brier_diff", "bit_for_bit_identical"]),
        "## 6. Transfer Summary",
        _md_table(summary_rows, ["pool", "calibrator", "mean_gap_brier", "gap_brier_ci_low", "gap_brier_ci_high", "mean_benefit_brier", "worse_than_raw_brier_share"]),
        "## 7. Label Budget Curve",
        _md_table(budget_rows, ["n", "calibrator", "mean_benefit_brier", "benefit_brier_ci_low", "benefit_brier_ci_high"]),
    ]
    (out_dir / "report.md").write_text("\n".join(report))
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["A", "B", "a", "b"], required=True)
    args = ap.parse_args()
    out = run_pilot_analysis(args.model, args.task.upper())
    print(f"wrote pilot analysis to {out}")


if __name__ == "__main__":
    main()
