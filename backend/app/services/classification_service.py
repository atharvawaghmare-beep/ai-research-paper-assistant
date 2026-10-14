"""
Service for paper category classification.

Uses a pre-trained TF-IDF + logistic regression model trained on the Cornell University
arXiv metadata dataset to predict arXiv categories for research papers based on title
and abstract.

The model must be exported as a joblib pickle and placed in `backend/ml_models/`.
See ml_models/README.md for training and export instructions.
"""

import os
import logging
from pathlib import Path
from typing import Optional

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


class ClassificationModel:
    """Loads and manages the category classification model."""

    def __init__(self):
        """Initialize the classification model.
        
        Attempts to load the model from `backend/ml_models/category_classifier.joblib`.
        If loading fails or the file doesn't exist, sets the model to None and logs a warning.
        The model can be used conditionally later.
        """
        self.model = None
        self.vectorizer = None
        self.categories = list(ARXIV_CATEGORIES.keys())
        self._load_model()

    def _load_model(self):
        """Load the trained model and vectorizer from disk."""
        if joblib is None:
            logger.warning("joblib not installed; category classification unavailable")
            return

        model_dir = Path(__file__).parent.parent.parent / "ml_models"
        model_path = model_dir / "category_classifier.joblib"
        vectorizer_path = model_dir / "category_vectorizer.joblib"

        if not model_path.exists():
            logger.warning(
                f"Model file not found at {model_path}. "
                "Category classification unavailable until model is trained and exported. "
                "See ml_models/README.md for instructions."
            )
            return

        if not vectorizer_path.exists():
            logger.warning(
                f"Vectorizer file not found at {vectorizer_path}. "
                "Both model and vectorizer must be exported together."
            )
            return

        try:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
            logger.info(
                f"Loaded category classification model from {model_path}. "
                f"Categories: {', '.join(self.categories)}"
            )
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            self.model = None
            self.vectorizer = None

    def predict_categories(
        self,
        title: str,
        abstract: str,
        threshold: float = 0.3,
    ) -> list[tuple[str, float]]:
        """Predict arXiv categories for a paper.

        Args:
            title: Paper title.
            abstract: Paper abstract.
            threshold: Confidence threshold (0-1) for inclusion in results.
                       Predictions below this are excluded.
                       Default: 0.3

        Returns:
            List of (category_code, confidence_score) tuples, sorted by score descending.
            Empty list if the model is not loaded or prediction fails.

        Example:
            >>> svc.predict_categories(
            ...     "Attention Is All You Need",
            ...     "The dominant sequence transduction models are based on complex recurrent..."
            ... )
            [('cs.LG', 0.92), ('cs.CL', 0.78), ('stat.ML', 0.45)]

        """
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        if self.model is None or self.vectorizer is None:
            logger.debug(
                "Classification model not available; returning empty predictions. "
                "Ensure ml_models/ contains category_classifier.joblib and "
                "category_vectorizer.joblib"
            )
            return []

        try:
            # Combine title and abstract for feature extraction
            text = f"{title}\n{abstract}"

            # Vectorize the input text using the stored vectorizer
            features = self.vectorizer.transform([text])

            # One-vs-Rest logistic regression exposes per-category probabilities,
            # which match the public 0-1 confidence contract.
            scores = self.model.predict_proba(features)[0]

            # Pair each category with its confidence score
            predictions = list(zip(self.categories, scores))

            predictions = [
                (cat, float(score))
                for cat, score in predictions
                if score >= threshold
            ]
            predictions.sort(key=lambda x: x[1], reverse=True)
            return predictions

        except Exception as e:
            logger.error(f"Error during category prediction: {e}", exc_info=True)
            return []

    def predict_categories_detailed(self, title: str, abstract: str) -> dict:
        """Phase 27 output shape for v1: v1 has no separate primary model and
        no calibration, so its primary is simply its highest label score and
        `calibrated` is False."""
        scores = dict(self.predict_categories(title, abstract, threshold=0.0))
        if not scores:
            return {"version": "v1", "available": False, "primary": None, "also_relevant": [], "scores": {}, "calibrated": False}
        primary = max(scores, key=scores.get)
        also = [(c, s) for c, s in sorted(scores.items(), key=lambda x: -x[1]) if c != primary and s >= 0.5]
        return {"version": "v1", "available": True, "primary": (primary, scores[primary]), "also_relevant": also, "scores": scores, "calibrated": False}


class ClassificationModelV2:
    """Phase 27 classifier (ml_models/category_classifier_v2.joblib, built by
    ml_models/v2/train_v2.py): per-label probabilities calibrated on held-out
    2023 papers with per-label decision thresholds, plus a separate primary
    category (softmax over the 9). Same predict_categories() contract as v1."""

    version = "v2"

    def __init__(self) -> None:
        self.bundle = None
        self.categories = list(ARXIV_CATEGORIES.keys())
        path = Path(__file__).parent.parent.parent / "ml_models" / "category_classifier_v2.joblib"
        if joblib is None or not path.exists():
            logger.warning("v2 classifier not available at %s", path)
            return
        try:
            self.bundle = joblib.load(path)
            self.categories = self.bundle["categories"]
            logger.info("Loaded v2 category classifier from %s", path)
        except Exception as e:
            logger.error("Failed to load v2 classifier: %s", e)
            self.bundle = None

    @property
    def available(self) -> bool:
        return self.bundle is not None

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

    def predict_categories(self, title: str, abstract: str, threshold: float = 0.3) -> list[tuple[str, float]]:
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not self.available:
            return []
        try:
            labels, _ = self.scores([f"{title}\n{abstract}"])
            predictions = [(c, float(s)) for c, s in zip(self.categories, labels[0]) if s >= threshold]
            predictions.sort(key=lambda x: x[1], reverse=True)
            return predictions
        except Exception as e:
            logger.error(f"Error during v2 category prediction: {e}", exc_info=True)
            return []

    def predict_categories_detailed(self, title: str, abstract: str) -> dict:
        """Primary category (calibrated softmax over the 9) and the other
        categories whose calibrated probability passes their own threshold."""
        if not self.available:
            return {"version": "v2", "available": False, "primary": None, "also_relevant": [], "scores": {}, "calibrated": True}
        labels, primary = self.scores([f"{title}\n{abstract}"])
        best = int(primary[0].argmax())
        thresholds = self.bundle["thresholds"]
        also = [
            (c, float(labels[0][j]))
            for j, c in enumerate(self.categories)
            if j != best and labels[0][j] >= thresholds[j]
        ]
        also.sort(key=lambda x: -x[1])
        return {
            "version": "v2",
            "available": True,
            "primary": (self.categories[best], float(primary[0][best])),
            "also_relevant": also,
            "scores": {c: float(s) for c, s in zip(self.categories, labels[0])},
            "calibrated": True,
        }


# Global instance - loaded once at app startup
_classification_model: Optional[ClassificationModel] = None
_classification_model_v2: Optional[ClassificationModelV2] = None


def get_classification_service() -> ClassificationModel:
    """Get the global classification service instance.

    Called once per FastAPI app startup to initialize the model.
    Later requests reuse this singleton.

    Phase 27: with CLASSIFIER_VERSION=v2 (and the v2 artifact present) the v2
    model is returned instead — same predict_categories() contract. The
    default (v1) path is unchanged.
    """
    global _classification_model, _classification_model_v2
    from app.config.settings import get_settings

    if get_settings().classifier_version == "v2":
        if _classification_model_v2 is None:
            _classification_model_v2 = ClassificationModelV2()
        if _classification_model_v2.available:
            return _classification_model_v2  # type: ignore[return-value]
        logger.warning("CLASSIFIER_VERSION=v2 but the v2 model is not available; using v1")
    if _classification_model is None:
        _classification_model = ClassificationModel()
    return _classification_model


def predict_categories_detailed(title: str, abstract: str) -> dict:
    """Phase 27: {"version", "available", "primary": (category, probability),
    "also_relevant": [(category, probability), ...], "scores": {...},
    "calibrated": bool} from the active classifier."""
    return get_classification_service().predict_categories_detailed(title, abstract)


def predict_categories(
    title: str,
    abstract: str,
    threshold: float = 0.3,
) -> list[tuple[str, float]]:
    """Convenience function to predict categories via the global service.

    Args:
        title: Paper title.
        abstract: Paper abstract.
        threshold: Confidence threshold (0-1). Default: 0.3

    Returns:
        List of (category_code, confidence_score) tuples, sorted by score descending.
    """
    svc = get_classification_service()
    return svc.predict_categories(title, abstract, threshold=threshold)
