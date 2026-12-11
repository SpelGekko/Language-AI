import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import math
import random
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from huggingface_hub import snapshot_download
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from detector.model import CASCADE_SHARE, COMPONENTS, SEED, PassThrough, TextModel, make_head, stack_inputs, stack_matrix
from detector.lm_features import classify, component_features, load_transformer
from detector.quant import int8_roundtrip_, save_int8

HERE = Path(__file__).parent
MODEL_DIR = HERE / "model"
CACHE = HERE / "cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if getattr(torch.version, "hip", None):
    def _layer_norm_forward(self, x):
        mu = x.mean(-1, keepdim=True)
        var = (x - mu).pow(2).mean(-1, keepdim=True)
        out = (x - mu) * torch.rsqrt(var + self.eps)
        return out * self.weight + self.bias if self.weight is not None else out

    torch.nn.LayerNorm.forward = _layer_norm_forward


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def download(repo):
    return snapshot_download(repo, allow_patterns=[
        "*.json", "*.safetensors", "*.bin", "*.model", "*.txt", "tokenizer*", "spm*", "merges*", "vocab*"],
        ignore_patterns=["*/*", "*.h5", "*.msgpack", "*.onnx", "*.ot", "*.tflite"])


def save_component(model, tok, name, bits=8):
    out = MODEL_DIR / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    model.config.save_pretrained(out)
    tok.save_pretrained(out)
    save_int8(model, out, bits)
    return out


def prepare_frozen(comp):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    path = download(comp["repo"])
    tok = AutoTokenizer.from_pretrained(path)
    if comp["kind"] == "emb":
        model = AutoModel.from_pretrained(path, dtype=torch.float32)
        k = max(comp["layers"])
        if k < model.config.num_hidden_layers:
            model.encoder.layer = model.encoder.layer[:k]
            model.config.num_hidden_layers = k
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    out = save_component(model, tok, comp["name"], comp.get("bits", 8))
    del model
    return load_transformer(comp["kind"], out)


def finetune(comp, path, tok, texts, labels, idx, seed):
    from transformers import AutoModelForSequenceClassification
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=2, dtype=torch.float32).to(DEVICE)
    model.train()

    n_layers = model.config.num_hidden_layers
    groups = []
    for name, p in model.named_parameters():
        if "embeddings" in name:
            depth = 0
        elif ".layer." in name:
            depth = int(name.split(".layer.")[1].split(".")[0]) + 1
        else:
            depth = n_layers + 1
        no_decay = name.endswith("bias") or "LayerNorm" in name
        groups.append({"params": [p], "lr": comp["lr"] * comp["layer_decay"] ** (n_layers + 1 - depth),
                       "weight_decay": 0.0 if no_decay else comp["weight_decay"]})
    opt = torch.optim.AdamW(groups, lr=comp["lr"])
    bs = comp["batch_size"]
    steps_per_epoch = math.ceil(len(idx) / bs)
    total = steps_per_epoch * comp["epochs"]
    warm = int(total * comp["warmup"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(1, warm), max(0.0, (total - s) / max(1, total - warm))))

    enc = tok([texts[i] for i in idx], truncation=True, max_length=256)
    y = torch.tensor(labels[idx])
    rng = np.random.RandomState(seed)
    for _ in range(comp["epochs"]):
        perm = rng.permutation(len(idx))
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            batch = tok.pad([{k: enc[k][j] for k in enc.keys()} for j in b], return_tensors="pt")
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = torch.nn.functional.cross_entropy(model(**batch).logits.float(), y[b].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
    model.eval()
    int8_roundtrip_(model, comp.get("bits", 8))
    return model


def train_finetuned(comp, texts, labels, folds):
    from transformers import AutoTokenizer
    name = comp["name"]
    cached = CACHE / f"{name}_oof.npy"
    if cached.exists() and (MODEL_DIR / name / "weights_int8.safetensors").exists():
        return np.load(cached)
    path = download(comp["repo"])
    tok = AutoTokenizer.from_pretrained(path)
    oof = np.zeros(len(labels))
    for k, (tr, va) in enumerate(folds):
        t0 = time.time()
        model = finetune(comp, path, tok, texts, labels, tr, seed=SEED + comp.get("seed", 0) + 1 + k)
        oof[va] = classify([texts[i] for i in va], model, tok)
        print(f"  {name} fold {k}: accuracy {((oof[va] > 0.5) == labels[va]).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
        del model
    model = finetune(comp, path, tok, texts, labels, np.arange(len(labels)), seed=SEED + comp.get("seed", 0))
    save_component(model.cpu(), tok, name, comp.get("bits", 8))
    del model
    if CACHE.exists():
        np.save(cached, oof)
    return oof


def frozen_features(comp, texts):
    cached = CACHE / f"{comp['name']}.npy"
    if cached.exists() and (MODEL_DIR / comp["name"] / "weights_int8.safetensors").exists():
        return np.load(cached)
    model, tok = prepare_frozen(comp)
    X = component_features(comp, texts, model.to(DEVICE), tok)
    del model
    if CACHE.exists():
        np.save(cached, X)
    return X


def cv_predictions(make, X, labels, folds, is_text=False):
    oof = np.zeros(len(labels))
    for tr, va in folds:
        if is_text:
            m = make().fit([X[i] for i in tr], labels[tr])
            oof[va] = m.predict_proba([X[i] for i in va])
        else:
            m = make().fit(X[tr], labels[tr])
            oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def main():
    set_seed(SEED)
    torch.set_num_threads(os.cpu_count() or 1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    MODEL_DIR.mkdir(exist_ok=True)
    print(f"device: {DEVICE}", flush=True)

    rows = load(HERE / "data" / "train.jsonl")
    texts = [r["text"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, labels))

    oof, heads = {}, {}
    for comp in COMPONENTS:
        t0 = time.time()
        name = comp["name"]
        if comp["kind"] == "text":
            make = lambda: TextModel(comp["C"], comp["style_weight"])
            oof[name] = cv_predictions(make, texts, labels, folds, is_text=True)
            heads[name] = make().fit(texts, labels)
        elif comp["kind"] == "ft":
            oof[name] = train_finetuned(comp, texts, labels, folds)
            heads[name] = PassThrough()
        else:
            X = frozen_features(comp, texts)
            make = lambda: make_head(comp["C"])
            oof[name] = cv_predictions(make, X, labels, folds)
            heads[name] = make().fit(X, labels)
        acc = ((oof[name] > 0.5) == labels).mean()
        print(f"{name:14s} cross-validated accuracy {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    metas, meta_oofs = [], []
    for k in range(1, len(COMPONENTS) + 1):
        inputs = stack_inputs(COMPONENTS, k)
        Z = stack_matrix(COMPONENTS, k, oof)
        meta_oof = cv_predictions(lambda: LogisticRegression(C=1.0), Z, labels, folds)
        meta = LogisticRegression(C=1.0).fit(Z, labels)
        metas.append(meta)
        meta_oofs.append(meta_oof)
        print(f"combiner of {inputs}: cross-validated accuracy {((meta_oof > 0.5) == labels).mean():.4f}, "
              f"weights {np.round(meta.coef_[0], 2).tolist()}", flush=True)

    k1 = sum(not c.get("cascade") for c in COMPONENTS)
    if k1 < len(COMPONENTS):
        p = meta_oofs[k1 - 1].copy()
        for _, va in folds:
            unsure = va[np.argsort(np.abs(p[va] - 0.5), kind="stable")[:math.ceil(CASCADE_SHARE * len(va))]]
            p[unsure] = meta_oofs[-1][unsure]
        print(f"cascade ({CASCADE_SHARE:.0%} of texts rescored): cross-validated accuracy {((p > 0.5) == labels).mean():.4f}", flush=True)

    joblib.dump({"components": COMPONENTS, "heads": heads, "metas": metas}, MODEL_DIR / "detector.joblib")
    print("saved model/detector.joblib")


if __name__ == "__main__":
    main()
