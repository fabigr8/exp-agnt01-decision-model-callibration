"""Phase 0 determinism check (protocol section 3): items x repeats x batch sizes on dev, canonical condition.

delta_max is the largest range of any option probability across all runs; the noise floor is eps = 2 * delta_max.

Usage: python src/determinism.py --config configs/pilot/pilot_a_d1.yaml
Output: results/phase0/<model>/determinism_task_<x>.json
"""

import argparse
import json

import numpy as np

from backends import D1Backend
from common import ROOT, derive_seed, load_yaml, read_jsonl, run_metadata
from conditions import option_orders
from run_grid import load_task, subsample_by_group

BATCH_SIZES = (1, 16, 64)
REPEATS = 3
N_ITEMS = 200


def summarise(runs):
    """runs: {(batch_size, repeat): array (items, options)}."""
    stack = np.stack(list(runs.values()))
    ref_top = stack[0].argmax(axis=1)
    within, per_batch = {}, {}
    for bs in sorted({b for b, _ in runs}):
        s = np.stack([v for (b, _), v in runs.items() if b == bs])
        within[bs] = float(np.ptp(s, axis=0).max())
        per_batch[bs] = s[0]
    delta_max = float(np.ptp(stack, axis=0).max())
    return {
        "delta_max": delta_max,
        "eps": 2 * delta_max,
        "within_batch_size_delta_max": within,
        "items_with_any_flip": int((stack.argmax(axis=2) != ref_top).any(axis=0).sum()),
        "n_items": int(stack.shape[1]),
        "n_runs": int(stack.shape[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_yaml(ap.parse_args().config)
    if cfg["backend"] != "d1":
        raise SystemExit("only the d1 backend is supported")
    task, model = cfg["task"], cfg["model"]
    paraphrases, options, template = load_task(task)
    order = option_orders(len(options), derive_seed(task, "order_O5"))["O0"]
    items = read_jsonl(ROOT / "data" / f"task_{task.lower()}" / "dev.jsonl")
    items, _ = subsample_by_group(items, N_ITEMS, derive_seed(task, "determinism"))
    requests = [{"question": paraphrases["P0"], "item": template.format(**it),
                 "options": [options[i]["text"] for i in order]} for it in items]

    backend = D1Backend(cfg)
    runs = {}
    for bs in BATCH_SIZES:
        for rep in range(REPEATS):
            out = [o for s in range(0, len(requests), bs) for o in backend.predict(requests[s:s + bs])]
            runs[(bs, rep)] = np.array([o["probs"] for o in out])
            print(f"task {task} batch_size {bs} repeat {rep} done")

    result = summarise(runs)
    out_path = ROOT / "results" / "phase0" / model / f"determinism_task_{task.lower()}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({**result, "metadata": run_metadata({"config": cfg})}, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
