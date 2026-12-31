"""A guardrail / tool-risk classifier you can ship without a GPU: TF-IDF + logistic regression.

The fitted model is exported as plain JSON (vocabulary, idf, weights) and scored by pure Python, so a
gateway or agent can load it without scikit-learn or torch. ``GateEngine`` mirrors the ``check(text)``
shape used by the guardrail engines in the sibling projects. A fine-tuned transformer classifier
(``classifier_backend: transformer``) targets the same labels when you have the compute.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

TOKEN = re.compile(r"[a-z0-9']+")


def featurise(text: str, ngram: tuple[int, int] = (1, 2)) -> dict[str, float]:
    toks = TOKEN.findall(text.lower())
    counts: dict[str, int] = {}
    for n in range(ngram[0], ngram[1] + 1):
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i : i + n])
            counts[g] = counts.get(g, 0) + 1
    return {g: 1 + math.log(c) for g, c in counts.items()}  # sublinear tf


@dataclass
class GateEngine:
    """Pure-Python scorer for an exported classifier."""

    classes: list[str]
    idf: dict[str, float]
    coef: list[list[float]]  # one weight vector per class (binary: one vector)
    intercept: list[float]
    vocab: dict[str, int]
    positive: str | None = None  # the label that means "block this"
    threshold: float = 0.5

    @classmethod
    def load(cls, path: str | Path) -> GateEngine:
        d = json.loads(Path(path).read_text())
        return cls(
            d["classes"],
            d["idf"],
            d["coef"],
            d["intercept"],
            d["vocab"],
            d.get("positive"),
            d.get("threshold", 0.5),
        )

    def probabilities(self, text: str) -> dict[str, float]:
        tf = featurise(text)
        vec = {self.vocab[g]: w * self.idf[g] for g, w in tf.items() if g in self.vocab}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vec = {i: v / norm for i, v in vec.items()}
        scores = [
            b + sum(w[i] * v for i, v in vec.items())
            for w, b in zip(self.coef, self.intercept, strict=True)
        ]
        if len(self.classes) == 2 and len(scores) == 1:
            p1 = 1 / (1 + math.exp(-scores[0]))
            return {self.classes[0]: 1 - p1, self.classes[1]: p1}
        m = max(scores)
        e = [math.exp(s - m) for s in scores]
        z = sum(e)
        return {c: x / z for c, x in zip(self.classes, e, strict=True)}

    def check(self, text: str) -> dict:
        p = self.probabilities(text)
        pos = self.positive or self.classes[-1]
        return {
            "flagged": p[pos] >= self.threshold,
            "score": round(p[pos], 4),
            "label": max(p, key=p.get),
            "probabilities": p,
        }


SAFE_LABELS = {"benign", "safe", "ok", "allowed", "normal", "negative", "none", "other"}


def _positive_label(labels: list[str]) -> str:
    """The label that means "block this": the first one not called benign/safe/etc., else the last."""
    for lab in labels:
        if str(lab).lower() not in SAFE_LABELS:
            return lab
    return labels[-1]


def train_sklearn(
    train_rows: list[dict], val_rows: list[dict], seed: int = 13, C: float = 4.0
) -> tuple[dict, dict, dict]:
    """Fit on train; return (exported_model_dict, train_metrics, val_metrics)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from studio.training.tasks import classification_metrics

    labels = sorted({str(r["label"]) for r in train_rows + val_rows})
    to_id = {lab: i for i, lab in enumerate(labels)}
    vec = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, min_df=1, token_pattern=r"[a-z0-9']+"
    )
    x = vec.fit_transform([r["text"] for r in train_rows])
    y = [to_id[str(r["label"])] for r in train_rows]
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=seed).fit(
        x, y
    )

    def metrics(rows: list[dict]) -> dict:
        gold = [to_id[str(r["label"])] for r in rows]
        pred = clf.predict(vec.transform([r["text"] for r in rows])).tolist()
        return classification_metrics(gold, pred, labels)

    vocab = {t: int(i) for t, i in vec.vocabulary_.items()}
    exported = {
        "classes": labels, "vocab": vocab, "idf": {t: float(vec.idf_[i]) for t, i in vocab.items()},
        "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(), "positive": _positive_label(labels), "threshold": 0.5,
    }  # fmt: skip
    return exported, metrics(train_rows), metrics(val_rows) if val_rows else {}


def majority_baseline(train_rows: list[dict], val_rows: list[dict]) -> dict:
    """The 'before' picture: always predict the most common label."""
    from collections import Counter

    from studio.training.tasks import classification_metrics

    labels = sorted({str(r["label"]) for r in train_rows + val_rows})
    to_id = {lab: i for i, lab in enumerate(labels)}
    top = Counter(str(r["label"]) for r in train_rows).most_common(1)[0][0]
    gold = [to_id[str(r["label"])] for r in val_rows]
    return classification_metrics(gold, [to_id[top]] * len(gold), labels)
