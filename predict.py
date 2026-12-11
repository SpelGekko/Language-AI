import time

T0 = time.time()

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import joblib
import numpy as np

from detector import model as detector
from detector.model import stack_matrix

TIME_BUDGET = 480

THRESHOLD_CAP = 0.5
MIN_TEXTS_FOR_ADAPTIVE = 100

CASCADE_STEP = 16


def write(path, rows, labels):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r, label in zip(rows, labels):
            f.write(json.dumps({"id": r["id"], "label": int(label)}) + "\n")
    os.replace(tmp, path)


def scores(bundle, probs, k, idx=None):
    return bundle["metas"][k - 1].decision_function(stack_matrix(bundle["components"], k, probs, idx))


def threshold(z):
    if len(z) >= MIN_TEXTS_FOR_ADAPTIVE:
        return float(np.clip(np.median(z), -THRESHOLD_CAP, THRESHOLD_CAP))
    return 0.0


def cascade(bundle, comps, k, texts, probs, z):
    from detector.lm_features import component_features, load_transformer
    deadline = T0 + TIME_BUDGET
    todo = np.argsort(np.abs(z - threshold(z)), kind="stable")[:math.ceil(detector.CASCADE_SHARE * len(texts))]
    z = z.copy()
    for j, comp in enumerate(comps):
        name = comp["name"]
        probs[name] = np.full(len(texts), np.nan)
        if len(todo) == 0 or deadline - time.time() < 60:
            break
        model, tok = load_transformer(comp["kind"], HERE / "model" / name, lowmem=True)
        start, chars, done = time.time(), 0, []
        try:
            for s in range(0, len(todo), CASCADE_STEP):
                idx = todo[s:s + CASCADE_STEP]
                size = sum(len(texts[i]) + 1 for i in idx)
                if chars and time.time() + (time.time() - start) / chars * size > deadline:
                    break
                X = component_features(comp, [texts[i] for i in idx], model, tok)
                probs[name][idx] = bundle["heads"][name].predict_proba(X)[:, 1]
                chars += size
                done.extend(idx)
        except Exception as e:
            print(f"{name} stopped: {e!r}", file=sys.stderr, flush=True)
        del model
        gc.collect()
        todo = np.array(done, dtype=int)
        if len(todo):
            z[todo] = scores(bundle, probs, k + j + 1, todo)
        print(f"{name}: rescored {len(todo)} texts, at {time.time() - T0:.0f}s", file=sys.stderr, flush=True)
    return z


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    out_path = sys.argv[2]
    texts = [str(r.get("text") or "") for r in rows]
    if not rows:
        write(out_path, rows, [])
        return

    bundle = joblib.load(HERE / "model" / "detector.joblib")
    comps = bundle["components"]
    first = [c for c in comps if not c.get("cascade")]
    later = comps[len(first):]
    assert all(c.get("cascade") for c in later), "cascade components must come last"
    probs = {comps[0]["name"]: bundle["heads"][comps[0]["name"]].predict_proba(texts)}
    done = 1
    z = scores(bundle, probs, done)
    write(out_path, rows, z > threshold(z))

    try:
        import torch
        torch.set_num_threads(1)
        from detector.lm_features import component_features, load_transformer
        for comp in first[1:]:
            model, tok = load_transformer(comp["kind"], HERE / "model" / comp["name"])
            X = component_features(comp, texts, model, tok, deadline=T0 + TIME_BUDGET)
            del model
            gc.collect()
            probs[comp["name"]] = bundle["heads"][comp["name"]].predict_proba(X)[:, 1]
            done += 1
            print(f"{comp['name']} done at {time.time() - T0:.0f}s", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"stopped after {done} components: {e!r}", file=sys.stderr, flush=True)
    z = scores(bundle, probs, done)

    if later and done == len(first):
        write(out_path, rows, z > threshold(z))
        try:
            z = cascade(bundle, later, done, texts, probs, z)
        except Exception as e:
            print(f"cascade failed: {e!r}", file=sys.stderr, flush=True)

    write(out_path, rows, z > threshold(z))
    print(f"used {done} of {len(first)} components, then the cascade; {time.time() - T0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
