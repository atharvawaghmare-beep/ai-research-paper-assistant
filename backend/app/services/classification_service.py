"""
Service for paper category classification — the arXiv category classifier.

One model: `ml_models/category_classifier_v2.joblib` (Phase 27, built by
ml_models/v2/train_v2.py). TF-IDF + all-MiniLM-L6-v2 features of title +
abstract, two outputs:
  * a calibrated probability for each of the 9 categories (one-vs-rest
    logistic regression + isotonic calibration), each with its own decision
    threshold tuned on held-out 2023 papers;
  * a primary category (temperature-scaled softmax over the 9).
The original TF-IDF classifier ("v1") was removed from the app on 2026-10-17;
its evaluation is kept as a record (ml_models/evaluation_report.txt,
eval/results/).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

try:
    import joblib
except ImportError:
    joblib = None

logger = logging.getLogger(__name__)

# Category constants - must match ARXIV_CATEGORIES in external_paper_service.py
ARXIV_CATEGORIES = {
    "cs.LG": "Machine Learning",
    "cs.AI": "Artificial Intelligence",
    "cs.CV": "Computer Vision",
    "cs.CL": "Computation and Language (NLP)",
    "cs.RO": "Robotics",
    "cs.NE": "Neural and Evolutionary Computing",
    "cs.IR": "Information Retrieval",
    "cs.CR": "Cryptography and Security",
    "stat.ML": "Statistics - Machine Learning",
}

MODEL_PATH = Path(__file__).parent.parent.parent / "ml_models" / "category_classifier_v2.joblib"
MODEL_ID = "v2"


class ClassificationModel:
    """The category classifier: calibrated per-label probabilities with
    per-label thresholds, plus a primary category."""

    version = MODEL_ID

    def __init__(self) -> None:
        self.bundle = None
        self.categories = list(ARXIV_CATEGORIES.keys())
        if joblib is None or not MODEL_PATH.exists():
            logger.warning("category classifier not available at %s (see ml_models/README.md)", MODEL_PATH)
            return
        try:
            self.bundle = joblib.load(MODEL_PATH)
            self.categories = self.bundle["categories"]
            logger.info("Loaded category classifier from %s", MODEL_PATH)
        except Exception as e:
            logger.error("Failed to load category classifier: %s", e)
            self.bundle = None

    @property
    def available(self) -> bool:
        return self.bundle is not None

    @property
    def thresholds(self) -> dict[str, float]:
        """Each category's tuned decision threshold on its calibrated probability."""
        return dict(zip(self.categories, self.bundle["thresholds"])) if self.available else {}

    def _embed(self, texts: list[str]):
        """Sentence embeddings with exactly the model the bundle was trained
        with: the app's shared embedder when it is that model (no second copy
        in memory), otherwise a separately loaded one."""
        import numpy as np

        from app.services import embedding_service

        name = self.bundle["embedder"]
        if embedding_service.model_name() == name:
            return np.asarray(embedding_service.embed_texts(texts), dtype=np.float32)
        if getattr(self, "_own_embedder", None) is None:
            from sentence_transformers import SentenceTransformer

            self._own_embedder = SentenceTransformer(name)
        return np.asarray(self._own_embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)

    def scores(self, texts: list[str]):
        """(calibrated label probabilities, primary-category distribution), each (n, 9)."""
        import numpy as np

        b = self.bundle
        features = b["vectorizer"].transform(texts)
        if b.get("features") == "tfidf+minilm":
            from scipy import sparse

            features = sparse.hstack([features, sparse.csr_matrix(self._embed(texts))]).tocsr()
        raw = b["label_model"].predict_proba(features)
        labels = np.column_stack([c.predict(raw[:, j]) for j, c in enumerate(b["calibrators"])])
        logits = np.full((len(texts), len(self.categories)), -1e9)
        logits[:, b["primary_model"].classes_] = b["primary_model"].decision_function(features) / b["primary_temperature"]
        logits -= logits.max(axis=1, keepdims=True)
        primary = np.exp(logits)
        primary /= primary.sum(axis=1, keepdims=True)
        return labels, primary

    def predict_categories(self, title: str, abstract: str, threshold: float | None = None) -> list[tuple[str, float]]:
        """(category, calibrated probability) pairs, best first.

        threshold=None (default): the categories that pass their own tuned
        threshold. A number keeps every category scoring at least that much —
        threshold=0.0 returns all nine scores (used for ranking)."""
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not self.available:
            return []
        try:
            labels, _ = self.scores([f"{title}\n{abstract}"])
            cut = self.thresholds
            predictions = [
                (c, float(s)) for c, s in zip(self.categories, labels[0]) if s >= (cut[c] if threshold is None else threshold)
            ]
            predictions.sort(key=lambda x: x[1], reverse=True)
            return predictions
        except Exception as e:
            logger.error(f"Error during category prediction: {e}", exc_info=True)
            return []

    def _detailed(self, label_row, primary_row) -> dict:
        best = int(primary_row.argmax())
        thresholds = self.bundle["thresholds"]
        also = [(c, float(label_row[j])) for j, c in enumerate(self.categories) if j != best and label_row[j] >= thresholds[j]]
        also.sort(key=lambda x: -x[1])
        return {
            "version": MODEL_ID,
            "available": True,
            "primary": (self.categories[best], float(primary_row[best])),
            "also_relevant": also,
            "scores": {c: float(s) for c, s in zip(self.categories, label_row)},
            "calibrated": True,
        }

    def predict_categories_detailed(self, title: str, abstract: str) -> dict:
        """Primary category (calibrated softmax over the 9) and the other
        categories whose calibrated probability passes their own threshold."""
        return self.predict_detailed_batch([(title, abstract)])[0]

    def predict_detailed_batch(self, papers: list[tuple[str, str]]) -> list[dict]:
        """predict_categories_detailed for many (title, abstract) pairs at once
        (one embedding batch — used for recommendation candidates and search
        results)."""
        if not self.available:
            return [unavailable() for _ in papers]
        if not papers:
            return []
        try:
            labels, primary = self.scores([f"{t}\n{a}" for t, a in papers])
            return [self._detailed(labels[i], primary[i]) for i in range(len(papers))]
        except Exception as e:
            logger.error(f"Error during category prediction: {e}", exc_info=True)
            return [unavailable() for _ in papers]


def unavailable() -> dict:
    return {"version": MODEL_ID, "available": False, "primary": None, "also_relevant": [], "scores": {}, "calibrated": True}


# Global instance - loaded once, on first use
_classification_model: ClassificationModel | None = None
_lock = threading.Lock()


def get_classification_service() -> ClassificationModel:
    """The process-wide classifier (loaded once; later calls reuse it)."""
    global _classification_model
    with _lock:
        if _classification_model is None:
            _classification_model = ClassificationModel()
    return _classification_model


def predict_categories_detailed(title: str, abstract: str) -> dict:
    """{"version", "available", "primary": (category, probability),
    "also_relevant": [(category, probability), ...], "scores": {...},
    "calibrated": True}."""
    return get_classification_service().predict_categories_detailed(title, abstract)


def predict_detailed_batch(papers: list[tuple[str, str]]) -> list[dict]:
    return get_classification_service().predict_detailed_batch(papers)


def predict_categories(
    title: str,
    abstract: str,
    threshold: float | None = None,
) -> list[tuple[str, float]]:
    """Convenience function to predict categories via the global service.

    Args:
        title: Paper title.
        abstract: Paper abstract.
        threshold: None (default) = each category's own tuned threshold;
            a number = keep every category with at least that probability.

    Returns:
        List of (category_code, calibrated_probability) tuples, best first.
    """
    return get_classification_service().predict_categories(title, abstract, threshold=threshold)


def as_display(detailed: dict) -> dict:
    """The shape every page shows: primary + also-relevant with names and
    calibrated percentages (JSON-friendly)."""

    def item(pair):
        category, probability = pair
        return {"category": category, "name": ARXIV_CATEGORIES.get(category, category), "probability": round(probability, 4)}

    return {
        "available": detailed["available"],
        "calibrated": detailed["calibrated"],
        "primary": item(detailed["primary"]) if detailed.get("primary") else None,
        "also_relevant": [item(p) for p in detailed.get("also_relevant", [])],
    }
