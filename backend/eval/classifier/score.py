"""Phase 21 classifier benchmark: score a classifier on the frozen temporal
split (dev = 2023, test = 2024-2025; built once by build_split.py).

Metrics: per-label precision/recall/F1, micro/macro/samples F1, Hamming loss,
subset accuracy, primary-category accuracy@1 (papers whose first-listed
category is one of the 9), calibration (ECE over every paper x label
probability, and over the top-1 score) with a reliability diagram, and an
"overlap" slice (abstract says "neural network"/"deep learning" and a true
label is among cs.LG / cs.CV / cs.CL / cs.NE / stat.ML). 95% CIs by bootstrap
over papers.

A classifier is plugged in as a `Predictor`: given texts it returns the 9
per-label scores, the per-label decision thresholds, and optionally its own
primary-category scores (v1 has none, so its primary is the top label score).
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parents[1]
BACKEND = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(BACKEND))

from common.stats import bootstrap_ci  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
CACHE = Path(__file__).resolve().parent / "cache"  # gitignored: texts read from the snapshot
SNAPSHOT = BACKEND / "ml_models" / "data" / "arxiv-metadata-oai-snapshot.json"
CATEGORIES = ["cs.LG", "cs.AI", "cs.CV", "cs.CL", "cs.RO", "cs.NE", "cs.IR", "cs.CR", "stat.ML"]
OVERLAP_LABELS = {"cs.LG", "cs.CV", "cs.CL", "cs.NE", "stat.ML"}
OVERLAP_TEXT = re.compile(r"neural network|deep learning", re.IGNORECASE)
ECE_BINS = 10


@dataclass
class Prediction:
    label_scores: np.ndarray  # (n, 9) probability-like scores, CATEGORIES order
    thresholds: np.ndarray  # (9,) decision threshold per label
    primary_scores: np.ndarray | None = None  # (n, 9) primary-category distribution, if the model has one


def load_split(split: str) -> list[dict]:
    name = {"dev": "dev", "test": "test"}[split]
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def load_texts(split: str, rows: list[dict]) -> list[str]:
    """Title + abstract per paper (the v1 training format), from a local cache
    built by one pass over the snapshot when missing."""
    cache = CACHE / f"{split}_texts.jsonl"
    if not cache.exists():
        wanted = {r["id"] for r in rows}
        found: dict[str, str] = {}
        with SNAPSHOT.open("rb") as fh:
            for raw in fh:
                if len(found) == len(wanted):
                    break
                start = raw.find(b'"id":"') + 6
                if raw[start : raw.find(b'"', start)].decode() not in wanted:
                    continue
                record = json.loads(raw)
                found[record["id"]] = f"{record.get('title') or ''}\n{record.get('abstract') or ''}"
        CACHE.mkdir(parents=True, exist_ok=True)
        with cache.open("w", encoding="utf-8") as out:
            for pid, text in found.items():
                out.write(json.dumps({"id": pid, "text": text}) + "\n")
    texts = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        texts[item["id"]] = item["text"]
    return [texts[r["id"]] for r in rows]


def _f1(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(denominator, dtype=float), where=denominator > 0)


def _ece(probabilities: np.ndarray, outcomes: np.ndarray) -> tuple[float, list[dict]]:
    bins = np.minimum((probabilities * ECE_BINS).astype(int), ECE_BINS - 1)
    ece, table = 0.0, []
    for b in range(ECE_BINS):
        mask = bins == b
        if not mask.any():
            table.append({"bin": b, "count": 0, "confidence": None, "accuracy": None})
            continue
        confidence, accuracy = float(probabilities[mask].mean()), float(outcomes[mask].mean())
        ece += mask.mean() * abs(confidence - accuracy)
        table.append({"bin": b, "count": int(mask.sum()), "confidence": confidence, "accuracy": accuracy})
    return float(ece), table


def reliability_svg(table: list[dict], title: str) -> str:
    """A small reliability diagram (predicted probability vs observed frequency)."""
    size, pad = 320, 40
    inner = size - 2 * pad
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size + 20}" font-family="sans-serif" font-size="11">',
        f'<rect width="{size}" height="{size + 20}" fill="white"/>',
        f'<text x="{size / 2}" y="16" text-anchor="middle" font-size="12">{title}</text>',
        f'<line x1="{pad}" y1="{size - pad + 20}" x2="{size - pad}" y2="{pad + 20}" stroke="#999" stroke-dasharray="4 3"/>',
        f'<rect x="{pad}" y="{pad + 20}" width="{inner}" height="{inner}" fill="none" stroke="#333"/>',
        f'<text x="{size / 2}" y="{size + 14}" text-anchor="middle">predicted probability</text>',
        f'<text x="12" y="{size / 2 + 20}" transform="rotate(-90 12 {size / 2 + 20})" text-anchor="middle">observed frequency</text>',
    ]
    width = inner / ECE_BINS
    for row in table:
        if row["accuracy"] is None:
            continue
        height = row["accuracy"] * inner
        x = pad + row["bin"] * width
        parts.append(f'<rect x="{x + 1:.1f}" y="{size - pad + 20 - height:.1f}" width="{width - 2:.1f}" height="{height:.1f}" fill="#6366f1" opacity="0.75"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def score(split: str, predict, name: str) -> dict:
    """Score `predict(texts) -> Prediction` on a split; returns metrics with CIs."""
    rows = load_split(split)
    texts = load_texts(split, rows)
    prediction: Prediction = predict(texts)
    y_true = np.array([[c in r["labels"] for c in CATEGORIES] for r in rows], dtype=bool)
    scores = prediction.label_scores
    y_pred = scores >= prediction.thresholds[None, :]
    tp, fp, fn = y_true & y_pred, ~y_true & y_pred, y_true & ~y_pred
    primary_source = prediction.primary_scores if prediction.primary_scores is not None else scores
    primary_index = {c: i for i, c in enumerate(CATEGORIES)}
    has_primary = np.array([r["primary"] in primary_index for r in rows])
    primary_true = np.array([primary_index.get(r["primary"], -1) for r in rows])
    primary_hit = primary_source.argmax(axis=1) == primary_true
    overlap = np.array([bool(OVERLAP_TEXT.search(t)) and bool(OVERLAP_LABELS & set(r["labels"])) for t, r in zip(texts, rows)])
    top1_conf = primary_source.max(axis=1)

    def micro(idx):
        t, p, n = tp[idx].sum(), fp[idx].sum(), fn[idx].sum()
        return float(2 * t / (2 * t + p + n)) if (2 * t + p + n) else 0.0

    def macro(idx):
        return float(_f1(tp[idx].sum(0), fp[idx].sum(0), fn[idx].sum(0)).mean())

    def samples_f1(idx):
        return float(_f1(tp[idx].sum(1), fp[idx].sum(1), fn[idx].sum(1)).mean())

    def primary(idx):
        mask = has_primary[idx]
        return float(primary_hit[idx][mask].mean()) if mask.any() else float("nan")

    def ece(idx):
        return _ece(scores[idx].ravel(), y_true[idx].ravel())[0]

    def metric(fn_, idx=None):
        base = np.arange(len(rows)) if idx is None else idx
        value = fn_(base)
        lo, hi = bootstrap_ci(len(base), lambda b: fn_(base[b]))
        return {"value": value, "ci95": [lo, hi], "n": int(len(base))}

    all_idx = np.arange(len(rows))
    overlap_idx = all_idx[overlap]
    ece_value, ece_table = _ece(scores.ravel(), y_true.ravel())
    top1_ece, top1_table = _ece(top1_conf[has_primary], primary_hit[has_primary])
    per_label = {}
    for i, c in enumerate(CATEGORIES):
        t, p, n = int(tp[:, i].sum()), int(fp[:, i].sum()), int(fn[:, i].sum())
        per_label[c] = {
            "support": int(y_true[:, i].sum()),
            "precision": t / (t + p) if t + p else 0.0,
            "recall": t / (t + n) if t + n else 0.0,
            "f1": 2 * t / (2 * t + p + n) if (2 * t + p + n) else 0.0,
            "threshold": float(prediction.thresholds[i]),
        }
    result = {
        "benchmark": "classifier",
        "system": name,
        "split": split,
        "papers": len(rows),
        "micro_f1": metric(micro),
        "macro_f1": metric(macro),
        "samples_f1": metric(samples_f1),
        "hamming_loss": {"value": float((y_true != y_pred).mean())},
        "subset_accuracy": {"value": float((y_true == y_pred).all(axis=1).mean())},
        "primary_accuracy_at_1": metric(primary),
        "ece_labels": metric(ece),
        "ece_top1": {"value": top1_ece},
        "overlap_slice": {
            "papers": int(overlap.sum()),
            "macro_f1": metric(macro, overlap_idx),
            "primary_accuracy_at_1": metric(primary, overlap_idx),
        },
        "per_label": per_label,
        "reliability_labels": ece_table,
        "reliability_top1": top1_table,
    }
    return result


def v1_predictor():
    """The current classifier (classification_service, unchanged): its
    one-vs-rest probabilities, decision threshold 0.5 per label (the
    estimator's own), no separate primary distribution."""
    from app.services.classification_service import ClassificationModel

    model = ClassificationModel()

    def predict(texts: list[str]) -> Prediction:
        scores = model.model.predict_proba(model.vectorizer.transform(texts))
        return Prediction(label_scores=np.asarray(scores), thresholds=np.full(len(CATEGORIES), 0.5))

    return predict


def v2_predictor():
    """Phase 27 classifier (ml_models/category_classifier_v2.joblib): calibrated
    per-label probabilities with its own per-label thresholds, and its separate
    primary-category distribution. None when the artifact doesn't exist."""
    from app.services.classification_service import ClassificationModelV2

    model = ClassificationModelV2()
    if not model.available:
        return None

    def predict(texts: list[str]) -> Prediction:
        labels, primary = model.scores(texts)
        return Prediction(label_scores=labels, thresholds=np.asarray(model.bundle["thresholds"]), primary_scores=primary)

    return predict


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    version = sys.argv[2] if len(sys.argv) > 2 else "v1"
    out = score(split, v2_predictor() if version == "v2" else v1_predictor(), version)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("reliability")}, indent=1))
