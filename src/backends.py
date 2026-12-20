"""Model backends. Each takes a list of requests and returns per-position option probabilities.

A request is {"question": str, "item": str, "options": [str, ...]} with options in presentation order.
A result is {"probs": [float, ...] (by position), "missing_mass": float | None, "flagged": bool, "raw": any}.
"""

import math
import os
import string

LABELS = string.ascii_uppercase


def label_probs(top_logprobs, n_options):
    """Option probabilities from first-token top_logprobs (protocol 2.1).

    top_logprobs: list of (token, logprob). Tokens are matched to labels after stripping whitespace;
    several tokens for one label are summed. If all labels are present, renormalise over them.
    If some are missing, they share the remaining mass 1 - sum(found) evenly, and the item is flagged.
    """
    labels = LABELS[:n_options]
    found = {}
    for token, lp in top_logprobs:
        t = token.strip()
        if t in labels:
            found[t] = found.get(t, 0.0) + math.exp(lp)
    total = sum(found.values())
    missing_mass = max(0.0, 1.0 - total)
    absent = [lab for lab in labels if lab not in found]
    if absent:
        share = missing_mass / len(absent)
        probs = [found.get(lab, share) for lab in labels]
        return probs, missing_mass, True
    return [found[lab] / total for lab in labels], missing_mass, False


def render_baseline_prompt(req):
    options = "\n".join(f"{LABELS[i]}. {opt}" for i, opt in enumerate(req["options"]))
    letters = ", ".join(LABELS[: len(req["options"])])
    return f"{req['question']}\n\n{req['item']}\n\nOptions:\n{options}\n\nAnswer with one letter only ({letters})."


class OpenAICompatBackend:
    """LLM logprob baseline via an OpenAI-compatible endpoint (configs/endpoints.yaml)."""

    def __init__(self, cfg):
        from openai import OpenAI

        api_key = os.environ.get(cfg["api_key_env"])
        if api_key is None:
            raise SystemExit(f"environment variable {cfg['api_key_env']} is not set")
        self.client = OpenAI(base_url=cfg["base_url"], api_key=api_key, timeout=cfg.get("timeout_s", 60))
        self.model = cfg["model"]
        self.top_logprobs = cfg["top_logprobs"]

    def predict(self, requests):
        results = []
        for req in requests:
            if len(req["options"]) > self.top_logprobs:
                raise SystemExit(f"{len(req['options'])} options but top_logprobs = {self.top_logprobs}")
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": render_baseline_prompt(req)}],
                temperature=0, max_tokens=1, logprobs=True, top_logprobs=self.top_logprobs,
            )
            first = resp.choices[0].logprobs.content[0].top_logprobs
            pairs = [(t.token, t.logprob) for t in first]
            probs, missing, flagged = label_probs(pairs, len(req["options"]))
            results.append({"probs": probs, "missing_mass": missing, "flagged": flagged,
                            "raw": {"top_logprobs": pairs, "served_model": resp.model}})
        return results


class D1Backend:
    """LiquidAI/d1-2B local decision-model backend (Phase 0).

    Model card metadata (verified from HuggingFace LiquidAI/d1-2B):
    - Revision hash: 8d1a2371d74692795ed438fef5c425f2978c80f0
    - Dtype: torch.bfloat16 on CUDA/MPS, torch.float32 on CPU
    - Tokenizer: LFM3-VL-2B tokenizer bundled with LiquidAI/d1-2B (vocab 128,000; bos='<|startoftext|>',
      eos='<|im_end|>', pad='<|pad|>')
    - Input format: model.system_one_batch([(state, {"q": {"type": "choice", "instructions": question,
      "criteria": {"A": opt0, "B": opt1, ...}}}), ...])
    - Option-key convention: uppercase letters A, B, C, ... in presentation order; output probabilities
      from answers["q"]["probabilities"] are mapped back by position.
    """

    DEFAULT_MODEL = "LiquidAI/d1-2B"
    DEFAULT_REVISION = "8d1a2371d74692795ed438fef5c425f2978c80f0"

    def __init__(self, cfg, model=None):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        torch.use_deterministic_algorithms(True)
        configured_model = cfg.get("model")
        self.model_id = (
            self.DEFAULT_MODEL
            if configured_model in (None, "", "d1", "d1-2b")
            else configured_model
        )
        self.revision = cfg.get("revision") or self.DEFAULT_REVISION
        if model is not None:
            self.model = model
            return

        from transformers import AutoModel

        device = cfg.get("device") or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
        dtype_name = cfg.get("dtype")
        dtype = getattr(torch, dtype_name) if dtype_name else (
            torch.float32 if device == "cpu" else torch.bfloat16
        )
        self.model = AutoModel.from_pretrained(
            self.model_id, revision=self.revision, trust_remote_code=True, dtype=dtype
        ).to(device)
        self.model.eval()

    def predict(self, requests):
        from backends_systemone import build_body, parse_answer

        if not requests:
            return []
        batch = [(req["item"], build_body(self.model_id, req)["questions"]) for req in requests]
        outputs = list(self.model.system_one_batch(batch))
        results = []
        for req, payload in zip(requests, outputs):
            probs, missing_mass, flagged, answer = parse_answer(payload, req["options"])
            usage = (payload.get("usage") or {}) if isinstance(payload, dict) else {}
            results.append({
                "probs": probs,
                "missing_mass": missing_mass,
                "flagged": flagged,
                "n_tokens": usage.get("input_tokens"),
                "raw": {"answer": answer, "usage": usage, "revision": self.revision},
            })
        return results


def _systemone(cfg):
    from backends_systemone import SystemOneBackend  # imported lazily: stdlib only, but keeps this module light
    return SystemOneBackend(cfg)


BACKENDS = {"openai_compat": OpenAICompatBackend, "d1": D1Backend, "systemone": _systemone}
