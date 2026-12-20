"""Post-hoc probability calibrators: temperature scaling, Platt scaling, isotonic regression."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _clip_renorm(probs, eps=1e-6):
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, eps, None)
    return p / np.sum(p, axis=-1, keepdims=True)


def _softmax(logits):
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def fit(kind, probs, labels, pos_index=0, eps=1e-6):
    """Fit a calibrator of `kind` ('temperature', 'platt', 'isotonic') on probs (N, K) and integer labels (N,)."""
    p = _clip_renorm(probs, eps)
    y = np.asarray(labels, dtype=int)
    n, k = p.shape

    if kind == "temperature":
        logp = np.log(p)

        def nll(log_t):
            t = float(np.exp(log_t))
            scaled = _softmax(logp / t)
            py = np.clip(scaled[np.arange(n), y], eps, None)
            return float(-np.mean(np.log(py)))

        res = minimize_scalar(nll, bounds=(-5.0, 5.0), method="bounded")
        return {"kind": "temperature", "temperature": float(np.exp(res.x)), "eps": eps}

    if kind == "platt":
        if k != 2:
            raise ValueError(f"platt calibrator requires binary probabilities (K=2), got K={k}")
        p_pos = p[:, pos_index]
        logit_p = np.log(p_pos / (1.0 - p_pos))
        y_bin = (y == pos_index).astype(int)
        if len(np.unique(y_bin)) < 2:
            coef, intercept = 1.0, 0.0
        else:
            clf = LogisticRegression(alpha=1e-12, solver="lbfgs", max_iter=1000)
            clf.fit(logit_p[:, None], y_bin)
            coef = float(clf.coef_[0, 0])
            intercept = float(clf.intercept_[0])
        return {"kind": "platt", "coef": coef, "intercept": intercept, "pos_index": pos_index, "eps": eps}

    if kind == "isotonic":
        if k != 2:
            raise ValueError(f"isotonic calibrator requires binary probabilities (K=2), got K={k}")
        p_pos = p[:, pos_index]
        y_bin = (y == pos_index).astype(float)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_pos, y_bin)
        return {"kind": "isotonic", "model": iso, "pos_index": pos_index, "eps": eps}

    raise ValueError(f"unknown calibrator kind: {kind!r}")


def apply(params, probs):
    """Apply fitted calibrator `params` to `probs` (N, K), returning calibrated probabilities summing to 1."""
    eps = params.get("eps", 1e-6)
    p = _clip_renorm(probs, eps)
    kind = params["kind"]

    if kind == "temperature":
        return _softmax(np.log(p) / params["temperature"])

    if kind == "platt":
        pos = params["pos_index"]
        p_pos = p[:, pos]
        logit_p = np.log(p_pos / (1.0 - p_pos))
        z = params["coef"] * logit_p + params["intercept"]
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        out = np.empty_like(p)
        out[:, pos] = p_cal
        out[:, 1 - pos] = 1.0 - p_cal
        return _clip_renorm(out, eps)

    if kind == "isotonic":
        pos = params["pos_index"]
        p_cal = np.asarray(params["model"].predict(p[:, pos]), dtype=float)
        out = np.empty_like(p)
        out[:, pos] = p_cal
        out[:, 1 - pos] = 1.0 - p_cal
        return _clip_renorm(out, eps)

    raise ValueError(f"unknown calibrator kind: {kind!r}")
