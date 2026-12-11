import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .style_features import style_matrix

SEED = 0

COMPONENTS = [
    {"name": "text", "kind": "text", "C": 3.0, "style_weight": 0.05, "fallback_only": True},
    {"name": "electra_ft", "kind": "ft", "repo": "google/electra-base-discriminator",
     "epochs": 5, "lr": 1e-4, "layer_decay": 0.8, "batch_size": 16, "weight_decay": 0.01, "warmup": 0.1, "bits": 4},
    {"name": "electra_small", "kind": "emb", "repo": "google/electra-small-discriminator", "layers": list(range(1, 13)), "C": 0.01},
    {"name": "electra_large", "kind": "emb", "repo": "google/electra-large-discriminator", "layers": list(range(1, 25)), "C": 0.0003,
     "cascade": True},
    {"name": "electra_ft2", "kind": "ft", "repo": "google/electra-base-discriminator",
     "epochs": 5, "lr": 1e-4, "layer_decay": 0.8, "batch_size": 16, "weight_decay": 0.01, "warmup": 0.1, "bits": 4,
     "seed": 100, "cascade": True, "average_with": "electra_ft"},
]

CASCADE_SHARE = 0.25


class TextModel:
    def __init__(self, C=3.0, style_weight=0.05):
        self.C, self.style_weight = C, style_weight

    def _features(self, texts, fit):
        S = np.nan_to_num(style_matrix(texts)[0])
        if fit:
            self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
            self.scaler = StandardScaler().fit(S)
            self.word.fit(texts)
            self.char.fit(texts)
        return sp.hstack([
            self.word.transform(texts),
            self.char.transform(texts),
            sp.csr_matrix(self.scaler.transform(S) * self.style_weight),
        ]).tocsr()

    def fit(self, texts, labels):
        X = self._features(texts, fit=True)
        self.lr = LogisticRegression(C=self.C, max_iter=5000, random_state=SEED).fit(X, labels)
        return self

    def predict_proba(self, texts):
        return self.lr.predict_proba(self._features(texts, fit=False))[:, 1]


class PassThrough:

    def predict_proba(self, X):
        p = np.asarray(X, dtype=float).reshape(-1)
        return np.column_stack([1 - p, p])


def make_head(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=SEED))


def stack_inputs(components, k):
    avail = components[:k]
    main = [c for c in avail if not c.get("fallback_only")] or avail
    names = [c["name"] for c in main if not c.get("average_with")]
    for c in main:
        if c.get("average_with"):
            i = names.index(c["average_with"])
            names[i] = names[i] + "+" + c["name"]
    return names


def stack_matrix(components, k, probs, idx=None):
    cols = []
    for name in stack_inputs(components, k):
        ps = [probs[n] if idx is None else probs[n][idx] for n in name.split("+")]
        cols.append(logit(np.mean(ps, axis=0)))
    return np.column_stack(cols)


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))
