"""Phase 27: train and export the v2 arXiv category classifier.

Design chosen on the dev split by experiments.py (see ml_models/README.md):
TF-IDF (200k uni+bigrams, scientific tokens, sublinear tf) on title + abstract,
trained on papers first submitted <= 2022; two outputs —
  * a multi-label head: one-vs-rest logistic regression per category, each
    calibrated (isotonic regression fitted on the separate 2023 calibration
    set) with its own decision threshold (maximum F1 on that set);
  * a primary-category head: multinomial logistic regression over the 9,
    trained on papers whose first-listed category is one of the 9, with a
    temperature fitted on the calibration set.

Writes ml_models/category_classifier_v2.joblib (one bundle) — the v1 files
(category_classifier.joblib / category_vectorizer.joblib) are never touched.

With --features tfidf+minilm the all-MiniLM-L6-v2 sentence embedding of the
same text is appended to the TF-IDF vector (the model name is stored in the
bundle; the app embeds with exactly that model).

Usage (from backend/):  python ml_models/v2/train_v2.py [--features tfidf|tfidf+minilm] [--balanced] [--C 4]
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
sys.path.insert(0, str(HERE))
from experiments import CATEGORIES, DATA, SCI_TOKENS, full_train_embeddings, labels, read, tune_thresholds  # noqa: E402

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"

OUT = BACKEND / "ml_models" / "category_classifier_v2.joblib"
V1_FILES = [BACKEND / "ml_models" / "category_classifier.joblib", BACKEND / "ml_models" / "category_vectorizer.joblib"]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> int:
    faulthandler.enable()
    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--C", type=float, default=4.0)
    parser.add_argument("--features", choices=["tfidf", "tfidf+minilm"], default="tfidf")
    args = parser.parse_args()
    v1_before = {p.name: p.stat().st_mtime_ns for p in V1_FILES}
    started = time.perf_counter()
    train, cal = read("train"), read("cal")
    y_train, y_cal = labels(train), labels(cal)
    vectorizer = TfidfVectorizer(
        max_features=200_000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.5, token_pattern=SCI_TOKENS, dtype=np.float32
    )
    X_train = vectorizer.fit_transform(r["text"] for r in train)
    X_cal = vectorizer.transform(r["text"] for r in cal)
    if args.features == "tfidf+minilm":
        from scipy import sparse

        X_train = sparse.hstack([X_train, sparse.csr_matrix(full_train_embeddings(train))]).tocsr()
        X_cal = sparse.hstack([X_cal, sparse.csr_matrix(np.load(DATA / "emb_cal.npy"))]).tocsr()
    label_model = OneVsRestClassifier(
        LogisticRegression(C=args.C, max_iter=2000, solver="liblinear", class_weight="balanced" if args.balanced else None)
    )
    label_model.fit(X_train, y_train)  # sequential: see experiments.py
    raw_cal = label_model.predict_proba(X_cal)
    calibrators = [IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_cal[:, j], y_cal[:, j]) for j in range(len(CATEGORIES))]
    calibrated_cal = np.column_stack([c.predict(raw_cal[:, j]) for j, c in enumerate(calibrators)])
    thresholds = tune_thresholds(calibrated_cal, y_cal)

    primary_rows = [i for i, r in enumerate(train) if r["primary"] in CATEGORIES]
    primary_model = LogisticRegression(C=args.C, max_iter=3000, solver="lbfgs")
    primary_model.fit(X_train[primary_rows], [CATEGORIES.index(train[i]["primary"]) for i in primary_rows])
    cal_rows = [i for i, r in enumerate(cal) if r["primary"] in CATEGORIES]
    cal_logits = np.zeros((len(cal_rows), len(CATEGORIES))) - 1e9
    cal_logits[:, primary_model.classes_] = primary_model.decision_function(X_cal[cal_rows])
    cal_truth = np.array([CATEGORIES.index(cal[i]["primary"]) for i in cal_rows])

    def nll(temperature: float) -> float:
        p = softmax(cal_logits / temperature)
        return float(-np.log(p[np.arange(len(cal_truth)), cal_truth] + 1e-12).mean())

    temperature = float(minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded").x)

    bundle = {
        "version": "v2",
        "categories": CATEGORIES,
        "vectorizer": vectorizer,
        "features": args.features,
        "embedder": EMBEDDER if args.features == "tfidf+minilm" else None,
        "label_model": label_model,
        "calibrators": calibrators,
        "thresholds": thresholds.tolist(),
        "primary_model": primary_model,
        "primary_temperature": temperature,
        "metadata": {
            "trained": time.strftime("%Y-%m-%d"),
            "train_papers": len(train),
            "train_years": "<= 2022",
            "calibration_papers": len(cal),
            "calibration_years": "2023 (disjoint from the frozen dev/test splits)",
            "features": "TF-IDF 200k uni+bigrams, scientific tokens, sublinear tf, title + abstract"
            + (f" + {EMBEDDER} embedding (L2-normalized, 384-d)" if args.features == "tfidf+minilm" else ""),
            "label_model": f"one-vs-rest logistic regression (liblinear, C={args.C}, class_weight={'balanced' if args.balanced else None}), isotonic calibration per label, per-label F1-optimal thresholds",
            "primary_model": f"multinomial logistic regression (C={args.C}) over the 9 categories, temperature {temperature:.3f}",
        },
    }
    joblib.dump(bundle, OUT, compress=3)
    v1_after = {p.name: p.stat().st_mtime_ns for p in V1_FILES}
    assert v1_before == v1_after, "v1 artifacts changed!"
    print(json.dumps({"saved": str(OUT), "MB": round(OUT.stat().st_size / 1e6, 1), "thresholds": dict(zip(CATEGORIES, thresholds.tolist())), "temperature": round(temperature, 3), "seconds": round(time.perf_counter() - started)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
