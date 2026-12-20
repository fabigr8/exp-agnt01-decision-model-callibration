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


def ece(probs, label_index, n_bins=15):
    """Equal-mass Expected Calibration Error on top-label confidence (descriptive only)."""
    # TODO: add kernel-smoothed ECE (smoothECE) if needed later.
    p = np.asarray(probs, dtype=float)
    y = np.asarray(label_index, dtype=int)
    n = len(y)
    if n == 0:
        return float("nan")
    conf = np.max(p, axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(float)
    order = np.argsort(conf, kind="mergesort")
    bins = np.array_split(order, min(n_bins, n))
    total = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        total += (len(b) / n) * abs(float(np.mean(correct[b])) - float(np.mean(conf[b])))
    return float(total)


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
