"""Pure-numpy calibration and consistency metrics (no I/O)."""

import numpy as np


def brier(probs, label_index):
    """Brier score summed over all classes (binary and multiclass).

    Supports a single distribution (1D) or a batch of distributions (2D, shape (N, K)).
    """
    p = np.asarray(probs, dtype=float)
    if p.ndim == 1:
        y = np.zeros_like(p)
        y[int(label_index)] = 1.0
        return float(np.sum((p - y) ** 2))
    idx = np.asarray(label_index, dtype=int)
    y = np.zeros_like(p)
    y[np.arange(len(idx)), idx] = 1.0
    return np.sum((p - y) ** 2, axis=1)


def log_loss(probs, label_index, eps=1e-6):
    """Natural-log negative log-likelihood after clipping to >= eps and renormalising."""
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, eps, None)
    p = p / np.sum(p, axis=-1, keepdims=True)
    if p.ndim == 1:
        return float(-np.log(p[int(label_index)]))
    idx = np.asarray(label_index, dtype=int)
    return -np.log(p[np.arange(len(idx)), idx])


def ece(probs, label_index, n_bins=10, binning="mass", debias=False, positive=None):
    """Expected calibration error, descriptive only (protocol section 6).

    positive: column of the positive class (binary tasks); None uses top-label confidence.
    binning: "mass" (equal-mass) or "width" (equal-width on [0, 1]).
    debias: False gives the plug-in L1 error. True gives the debiased root-mean-square error of
    Kumar et al. (2019): the per-bin sampling variance is subtracted from the squared gap.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(label_index, dtype=int)
    n = len(y)
    if n == 0:
        return float("nan")
    if positive is None:
        conf = np.max(p, axis=1)
        hit = (np.argmax(p, axis=1) == y).astype(float)
    else:
        conf = p[:, positive]
        hit = (y == positive).astype(float)
    if binning == "mass":
        bins = np.array_split(np.argsort(conf, kind="mergesort"), min(n_bins, n))
    elif binning == "width":
        which = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
        bins = [np.flatnonzero(which == b) for b in range(n_bins)]
    else:
        raise ValueError(f"unknown binning: {binning!r}")
    total = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        acc = float(np.mean(hit[b]))
        gap = acc - float(np.mean(conf[b]))
        if not debias:
            total += (len(b) / n) * abs(gap)
        elif len(b) > 1:  # a single-item bin has no variance estimate and is left out
            total += (len(b) / n) * (gap**2 - acc * (1.0 - acc) / (len(b) - 1))
    return float(np.sqrt(max(total, 0.0)) if debias else total)


def argmax_flip(probs_a, probs_b):
    """Indicator (0/1) of whether the predicted argmax class differs between probs_a and probs_b."""
    a = np.asarray(probs_a, dtype=float)
    b = np.asarray(probs_b, dtype=float)
    if a.ndim == 1:
        return int(np.argmax(a) != np.argmax(b))
    return (np.argmax(a, axis=1) != np.argmax(b, axis=1)).astype(float)


def jsd(probs_a, probs_b, eps=1e-12):
    """Jensen-Shannon divergence in bits (base 2) between probs_a and probs_b."""
    p = np.clip(np.asarray(probs_a, dtype=float), eps, None)
    p = p / np.sum(p, axis=-1, keepdims=True)
    q = np.clip(np.asarray(probs_b, dtype=float), eps, None)
    q = q / np.sum(q, axis=-1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m), axis=-1)
    kl_qm = np.sum(q * np.log2(q / m), axis=-1)
    out = 0.5 * (kl_pm + kl_qm)
    return float(out) if np.asarray(probs_a).ndim == 1 else out


def signed_drift(probs_a, probs_b, pos_index=0):
    """Signed change in probability of the positive class (probs_b - probs_a) for binary tasks."""
    a = np.asarray(probs_a, dtype=float)
    b = np.asarray(probs_b, dtype=float)
    if a.ndim == 1:
        return float(b[pos_index] - a[pos_index])
    return b[:, pos_index] - a[:, pos_index]


def cluster_bootstrap(values, groups, stat=np.mean, n_boot=1000, seed=0):
    """Cluster-bootstrap percentile 95% confidence interval resampling whole group_ids.

    Returns (point_estimate, ci_low, ci_high).
    """
    vals = np.asarray(values, dtype=float)
    grps = np.asarray(groups)
    point = float(stat(vals))
    unique_groups = np.unique(grps)
    if len(unique_groups) == 0:
        return point, float("nan"), float("nan")
    buckets = [vals[grps == g] for g in unique_groups]
    rng = np.random.default_rng(seed)
    n_g = len(buckets)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        sample = np.concatenate([buckets[j] for j in idx])
        boots[i] = float(stat(sample))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


# --- Consistency (02 Terms, protocol section 6). probs has shape (items, conditions, options). ---


def margin(probs):
    """Top probability minus runner-up, along the last axis (|2p - 1| for two options)."""
    top2 = np.sort(np.asarray(probs, dtype=float), axis=-1)[..., -2:]
    return top2[..., 1] - top2[..., 0]


def disagree(probs_a, probs_b, eps):
    """True where top options differ and both margins exceed the noise floor eps."""
    a = np.asarray(probs_a, dtype=float)
    b = np.asarray(probs_b, dtype=float)
    return (np.argmax(a, axis=-1) != np.argmax(b, axis=-1)) & (margin(a) > eps) & (margin(b) > eps)


def pairwise_disagreement(probs, eps):
    """Per item: share of condition pairs that disagree."""
    p = np.asarray(probs, dtype=float)
    i, j = np.triu_indices(p.shape[1], k=1)
    return disagree(p[:, i], p[:, j], eps).mean(axis=1)


def flip_rate_vs_reference(probs, eps, ref=0):
    """Per item: mean disagreement of the non-reference conditions with condition `ref`."""
    p = np.asarray(probs, dtype=float)
    others = np.delete(p, ref, axis=1)
    return disagree(others, p[:, [ref]], eps).mean(axis=1)


def unanimous(probs, eps):
    """Per item: True if no pair of conditions disagrees."""
    return pairwise_disagreement(probs, eps) == 0


def probability_drift(probs, ref=0):
    """Per item: mean |change in P(reference top option)| over the non-reference conditions."""
    p = np.asarray(probs, dtype=float)
    top = np.argmax(p[:, ref], axis=-1)
    p_top = p[np.arange(len(p)), :, top]
    return np.abs(np.delete(p_top, ref, axis=1) - p_top[:, [ref]]).mean(axis=1)


# --- Uncertainty and multiplicity (02 Terms and Primary tests) ---


def _group_members(groups):
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    return [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)]


def bootstrap_replicates(stat, groups, calib_groups=None, n_boot=2000, seed=0):
    """Cluster-bootstrap replicates of a statistic.

    stat(test_idx) or, with calib_groups, stat(test_idx, calib_idx) returns a float. Comparisons are
    paired because stat applies the same indices to every condition and method. Calibrators fitted
    inside stat on calib_idx are refitted in every replicate. Resamples depend only on the seed, not
    on stat.
    """
    pools = [_group_members(groups)]
    if calib_groups is not None:
        pools.append(_group_members(calib_groups))
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    for b in range(n_boot):
        idx = [np.concatenate([m[j] for j in rng.integers(0, len(m), size=len(m))]) for m in pools]
        reps[b] = stat(*idx)
    return reps


def percentile_interval(reps, level=0.95):
    lo, hi = np.percentile(reps, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def p_value_at_least(reps, sesoi):
    """p for the claim theta >= sesoi (H1-H4, H6)."""
    reps = np.asarray(reps, dtype=float)
    return float((1 + np.sum(reps < sesoi)) / (1 + len(reps)))


def p_value_below(reps, margin_):
    """p for the non-inferiority claim theta < margin (H5)."""
    reps = np.asarray(reps, dtype=float)
    return float((1 + np.sum(reps >= margin_)) / (1 + len(reps)))


def holm(p_values):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="mergesort")
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def verdict(p_adjusted, interval, threshold, non_inferiority=False, alpha=0.05):
    """'supported', 'refuted' or 'inconclusive' (02, Verdicts)."""
    if p_adjusted <= alpha:
        return "supported"
    lo, hi = interval
    wrong_side = lo >= threshold if non_inferiority else hi < threshold
    return "refuted" if wrong_side else "inconclusive"
