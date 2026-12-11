import time

import numpy as np
import torch
import torch.nn.functional as F

LM_FEATURES = ["lp_mean", "lp_std", "lp_min", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90",
               "logrank_mean", "r1", "r5", "r10", "r100", "r1000", "ent_mean", "ent_std",
               "lp_plus_H_mean", "fastdetect", "ntok"]


class TimeUp(Exception):
    """Raised when a component would not finish before the deadline."""


class _Progress:

    def __init__(self, texts, deadline):
        self.deadline, self.t0 = deadline, time.time()
        self.total = sum(len(t) + 1 for t in texts)
        self.done = 0

    def check(self):
        if self.deadline is None or self.done == 0:
            return
        now = time.time()
        projected = now + (now - self.t0) * (self.total - self.done) / self.done
        if projected > self.deadline:
            raise TimeUp(f"projected to end {projected - now:.0f}s from now, past the deadline")

    def add(self, texts):
        self.done += sum(len(t) + 1 for t in texts)


@torch.inference_mode()
def layer_means(texts, model, tok, layers, bs=16, max_length=256, deadline=None):
    order = np.argsort([len(t) for t in texts], kind="stable")
    dev = next(model.parameters()).device
    blocks = model.encoder.layer
    pooled, mask = {}, {}

    def hook(layer):
        def fn(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            pooled[layer] = (h * mask["m"]).sum(1) / mask["m"].sum(1)
        return fn

    handles = [blocks[l - 1].register_forward_hook(hook(l)) for l in layers]
    out = None
    progress = _Progress(texts, deadline)
    try:
        for s in range(0, len(texts), bs):
            progress.check()
            idx = order[s:s + bs]
            progress.add([texts[i] for i in idx])
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            mask["m"] = enc["attention_mask"].unsqueeze(-1).float()
            model(**enc)
            feats = torch.cat([pooled[l] for l in layers], 1).float().cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), feats.shape[1]), dtype=np.float32)
            out[idx] = feats
    finally:
        for h in handles:
            h.remove()
    return out


def _per_text(lp, rank, H, V):
    q = np.quantile(lp, [0.1, 0.25, 0.5, 0.75, 0.9])
    return [lp.mean(), lp.std(), lp.min(), *q, np.log(rank).mean(),
            (rank == 1).mean(), (rank <= 5).mean(), (rank <= 10).mean(),
            (rank <= 100).mean(), (rank <= 1000).mean(), H.mean(), H.std(),
            (lp + H).mean(), (lp + H).sum() / np.sqrt(V.sum() + 1e-8), float(len(lp))]


@torch.inference_mode()
def lm_stats(texts, model, tok, bs=4, max_length=256, deadline=None):
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    vocab = len(tok)
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.zeros((len(texts), len(LM_FEATURES)))
    progress = _Progress(texts, deadline)
    for s in range(0, len(texts), bs):
        progress.check()
        idx = order[s:s + bs]
        progress.add([texts[i] for i in idx])
        ids = [[bos] + tok(texts[i], add_special_tokens=False)["input_ids"][:max_length - 1] for i in idx]
        L = max(len(x) for x in ids)
        inp = torch.zeros(len(ids), L, dtype=torch.long)
        att = torch.zeros(len(ids), L, dtype=torch.long)
        for j, x in enumerate(ids):
            inp[j, :len(x)] = torch.tensor(x)
            att[j, :len(x)] = 1
        dev = next(model.parameters()).device
        logits = model(input_ids=inp.to(dev), attention_mask=att.to(dev)).logits[:, :-1, :vocab].float().cpu()
        logq = F.log_softmax(logits, -1)
        del logits
        tgt = inp[:, 1:]
        lp = logq.gather(-1, tgt[..., None])[..., 0]
        rank = (logq > lp[..., None]).sum(-1) + 1
        p = logq.exp()
        plogq = p * logq
        H = -plogq.sum(-1)
        V = (plogq * logq).sum(-1) - H * H
        del logq, p, plogq
        for j, i in enumerate(idx):
            n = len(ids[j]) - 1
            out[i] = _per_text(lp[j, :n].numpy(), rank[j, :n].numpy(), H[j, :n].numpy(), V[j, :n].numpy())
    return out


def load_transformer(kind, path, lowmem=False):
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

    from .quant import load_int8_into, load_int8_lowmem
    tok = AutoTokenizer.from_pretrained(path)
    from transformers import AutoModelForSequenceClassification
    cls = {"emb": AutoModel, "ft": AutoModelForSequenceClassification, "lm": AutoModelForCausalLM}[kind]
    if lowmem:
        return load_int8_lowmem(cls, path), tok
    config = AutoConfig.from_pretrained(path)
    model = cls.from_config(config).float().eval()
    load_int8_into(model, path)
    return model, tok


@torch.inference_mode()
def classify(texts, model, tok, bs=16, max_length=256, deadline=None):
    order = np.argsort([len(t) for t in texts], kind="stable")
    dev = next(model.parameters()).device
    out = np.zeros(len(texts))
    progress = _Progress(texts, deadline)
    for s in range(0, len(texts), bs):
        progress.check()
        idx = order[s:s + bs]
        progress.add([texts[i] for i in idx])
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        logits = model(**enc).logits.float()
        out[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    return out


def component_features(comp, texts, model, tok, deadline=None):
    if comp["kind"] == "emb":
        return layer_means(texts, model, tok, comp["layers"], deadline=deadline)
    if comp["kind"] == "ft":
        return classify(texts, model, tok, deadline=deadline)
    return lm_stats(texts, model, tok, deadline=deadline)
