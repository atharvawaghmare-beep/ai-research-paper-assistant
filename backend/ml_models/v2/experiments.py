"""Phase 27: compare classifier designs on the DEV split (2023). Thresholds
and calibration are fitted on the separate calibration set (cal.jsonl,
2023, disjoint from dev and test); test is never touched here.

Each design reports dev macro / micro F1 at the plain 0.5 threshold and at
per-label thresholds tuned on cal, and primary-category accuracy@1 (from the
label scores and from a separate multinomial "primary" head).

Usage (from backend/):  python ml_models/v2/experiments.py [tfidf|embed|full]
Writes ml_models/data/v2/experiments_<kind>.json.
"""

from __future__ import annotations

import faulthandler
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
from classifier.score import CATEGORIES, load_split, load_texts  # noqa: E402

DATA = BACKEND / "ml_models" / "data" / "v2"
SCI_TOKENS = r"(?u)\b[a-zA-Z][\w\-]*\w\b|\b\d+(?:\.\d+)?%?"
GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def labels(rows: list[dict]) -> np.ndarray:
    return np.array([[c in r["labels"] for c in CATEGORIES] for r in rows], dtype=np.int8)


def tune_thresholds(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    best = np.full(len(CATEGORIES), 0.5)
    for j in range(len(CATEGORIES)):
        f1s = []
        for t in GRID:
            pred = scores[:, j] >= t
            tp = (pred & (y[:, j] == 1)).sum()
            fp = (pred & (y[:, j] == 0)).sum()
            fn = (~pred & (y[:, j] == 1)).sum()
            f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
        best[j] = GRID[int(np.argmax(f1s))]
    return best


def f1s(y: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    tp = (pred & (y == 1)).sum(0)
    fp = (pred & (y == 0)).sum(0)
    fn = (~pred & (y == 1)).sum(0)
    macro = float(np.mean(np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(tp)), where=(2 * tp + fp + fn) > 0)))
    micro = float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum()))
    return macro, micro


def primary_accuracy(rows: list[dict], scores: np.ndarray) -> float:
    index = {c: i for i, c in enumerate(CATEGORIES)}
    mask = np.array([r["primary"] in index for r in rows])
    truth = np.array([index.get(r["primary"], -1) for r in rows])
    return float((scores.argmax(1) == truth)[mask].mean())


def evaluate(name, X_train, X_cal, X_dev, y_train, y_cal, y_dev, train, cal, dev, class_weight=None, C=1.0) -> dict:
    t0 = time.perf_counter()
    model = OneVsRestClassifier(
        LogisticRegression(C=C, max_iter=2000, class_weight=class_weight, solver="liblinear")
    )
    # Sequential: worker processes start from the base interpreter without the
    # venv's packages here (Smart App Control), and liblinear is not safe to run
    # in several threads at once (it crashed the process).
    model.fit(X_train, y_train)
    cal_scores, dev_scores = model.predict_proba(X_cal), model.predict_proba(X_dev)
    thresholds = tune_thresholds(cal_scores, y_cal)
    primary_rows = [i for i, r in enumerate(train) if r["primary"] in CATEGORIES]
    head = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    head.fit(X_train[primary_rows], [CATEGORIES.index(train[i]["primary"]) for i in primary_rows])
    head_scores = np.zeros((X_dev.shape[0], len(CATEGORIES)))
    head_scores[:, head.classes_] = head.predict_proba(X_dev)
    out = {
        "design": name,
        "fit_seconds": round(time.perf_counter() - t0),
        "dev_macro_f1@0.5": f1s(y_dev, dev_scores >= 0.5)[0],
        "dev_micro_f1@0.5": f1s(y_dev, dev_scores >= 0.5)[1],
        "dev_macro_f1@tuned": f1s(y_dev, dev_scores >= thresholds)[0],
        "dev_micro_f1@tuned": f1s(y_dev, dev_scores >= thresholds)[1],
        "dev_primary_acc@1_labels": primary_accuracy(dev, dev_scores),
        "dev_primary_acc@1_head": primary_accuracy(dev, head_scores),
        "thresholds": dict(zip(CATEGORIES, thresholds.tolist())),
    }
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k != "thresholds"}), flush=True)
    return out


def full_train_embeddings(train: list[dict], part_size: int = 20_000) -> np.ndarray:
    """MiniLM embeddings of every training paper, cached as emb_train_full.npy.
    Built in resumable parts (~46 papers/s on this CPU); rows already embedded
    for the 60k subset (emb_train_sub.npy, same seed) are reused."""
    final = DATA / "emb_train_full.npy"
    if final.exists():
        return np.load(final)
    from app.services.embedding_service import embed_texts

    known: dict[int, np.ndarray] = {}
    sub_path = DATA / "emb_train_sub.npy"
    if sub_path.exists():
        sub = np.random.default_rng(27).choice(len(train), size=min(60_000, len(train)), replace=False)
        known = dict(zip(sub.tolist(), np.load(sub_path)))
    parts = []
    for start in range(0, len(train), part_size):
        path = DATA / f"emb_train_part{start // part_size:03d}.npy"
        if not path.exists():
            idx = range(start, min(start + part_size, len(train)))
            todo = [i for i in idx if i not in known]
            fresh = dict(zip(todo, np.asarray(embed_texts([train[i]["text"] for i in todo]), dtype=np.float32))) if todo else {}
            np.save(path, np.stack([known[i] if i in known else fresh[i] for i in idx]).astype(np.float32))
            print(f"[{time.strftime('%H:%M:%S')}] embedded part {path.name} ({len(todo)} new)", flush=True)
        parts.append(np.load(path))
    array = np.concatenate(parts)
    np.save(final, array)
    for start in range(0, len(train), part_size):
        (DATA / f"emb_train_part{start // part_size:03d}.npy").unlink()
    return array


def main() -> int:
    faulthandler.enable()
    kind = sys.argv[1] if len(sys.argv) > 1 else "tfidf"
    train, cal = read("train"), read("cal")
    dev = load_split("dev")
    dev_texts = load_texts("dev", dev)
    y_train, y_cal, y_dev = labels(train), labels(cal), labels(dev)
    results = []
    if kind == "tfidf":
        designs = [
            ("tfidf_v1_settings (5k, retrained on the fixed data)", dict(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, min_df=5, max_df=0.8), {}),
            ("tfidf_200k_sci", dict(max_features=200_000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.5, token_pattern=SCI_TOKENS, dtype=np.float32), {"C": 4.0}),
            ("tfidf_200k_sci_balanced", None, {"C": 4.0, "class_weight": "balanced"}),
        ]
        cache = None
        for name, vec_params, fit_params in designs:
            print(f"[{time.strftime('%H:%M:%S')}] {name}", flush=True)
            if vec_params is not None:
                vectorizer = TfidfVectorizer(**vec_params)
                X_train = vectorizer.fit_transform(r["text"] for r in train)
                cache = (X_train, vectorizer.transform(r["text"] for r in cal), vectorizer.transform(dev_texts))
            results.append(evaluate(name, *cache, y_train, y_cal, y_dev, train, cal, dev, **fit_params))
    elif kind == "full":
        # The 60k comparison favoured tfidf+minilm slightly; decide on the full
        # training set: both designs, same data, picked by dev macro F1.
        E_train = full_train_embeddings(train)
        E_cal, E_dev = np.load(DATA / "emb_cal.npy"), np.load(DATA / "emb_dev.npy")
        vectorizer = TfidfVectorizer(max_features=200_000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.5, token_pattern=SCI_TOKENS, dtype=np.float32)
        T_train = vectorizer.fit_transform(r["text"] for r in train)
        T_cal, T_dev = vectorizer.transform(r["text"] for r in cal), vectorizer.transform(dev_texts)
        results.append(evaluate("tfidf_200k_sci_full", T_train, T_cal, T_dev, y_train, y_cal, y_dev, train, cal, dev, C=4.0))
        combine = lambda T, E: sparse.hstack([T, sparse.csr_matrix(E)]).tocsr()  # noqa: E731
        results.append(evaluate("tfidf+minilm_full", combine(T_train, E_train), combine(T_cal, E_cal), combine(T_dev, E_dev), y_train, y_cal, y_dev, train, cal, dev, C=4.0))
    else:
        from app.services.embedding_service import embed_texts

        # A fair, affordable comparison: MiniLM embeds ~46 abstracts/s on this
        # CPU (full training data would take ~2 h), so embeddings, TF-IDF and
        # both concatenated are all trained on the same 60k-paper subset.
        rng = np.random.default_rng(27)
        sub = rng.choice(len(train), size=min(60_000, len(train)), replace=False)
        train_sub = [train[i] for i in sub]
        y_sub = labels(train_sub)

        def cached(name, texts):
            path = DATA / f"emb_{name}.npy"
            if path.exists():
                return np.load(path)
            array = np.asarray(embed_texts(texts), dtype=np.float32)
            np.save(path, array)
            return array

        E_train = cached("train_sub", [r["text"] for r in train_sub])
        E_cal = cached("cal", [r["text"] for r in cal])
        E_dev = cached("dev", dev_texts)
        print(f"[{time.strftime('%H:%M:%S')}] embeddings ready", flush=True)
        results.append(evaluate("minilm_embeddings_60k", E_train, E_cal, E_dev, y_sub, y_cal, y_dev, train_sub, cal, dev, C=4.0))
        vectorizer = TfidfVectorizer(max_features=200_000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.5, token_pattern=SCI_TOKENS, dtype=np.float32)
        T_train = vectorizer.fit_transform(r["text"] for r in train_sub)
        T_cal, T_dev = vectorizer.transform(r["text"] for r in cal), vectorizer.transform(dev_texts)
        results.append(evaluate("tfidf_200k_sci_60k", T_train, T_cal, T_dev, y_sub, y_cal, y_dev, train_sub, cal, dev, C=4.0))
        combine = lambda T, E: sparse.hstack([T, sparse.csr_matrix(E)]).tocsr()  # noqa: E731
        results.append(evaluate("tfidf+minilm_60k", combine(T_train, E_train), combine(T_cal, E_cal), combine(T_dev, E_dev), y_sub, y_cal, y_dev, train_sub, cal, dev, C=4.0))
    (DATA / f"experiments_{kind}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
