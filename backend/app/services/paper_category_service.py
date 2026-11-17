"""The predicted arXiv categories of a paper in the library (the classifier's
primary category + also-relevant categories with calibrated percentages) —
shown under the paper's title and used for the interest profile of papers that
carry no arXiv categories of their own.

The text classified is the paper's title plus its abstract: the arXiv
abstract stored at import time when there is one, otherwise the text of the
paper's first detected section (usually its Abstract). Predictions are cached
per paper file, so the dashboard doesn't re-read every PDF on each visit."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from app.models.uploaded_paper import UploadedPaper
from app.services.classification_service import MODEL_ID, as_display, predict_categories_detailed

logger = logging.getLogger(__name__)
ABSTRACT_CHARS = 2000
_cache: dict[tuple, dict] = {}
_cache_lock = threading.Lock()


def _abstract(paper: UploadedPaper) -> str:
    metadata = paper.paper_metadata or {}
    if metadata.get("abstract"):
        return str(metadata["abstract"])[:ABSTRACT_CHARS]
    try:
        from app.services.paper_structure_service import extract_structure_with_text, section_text

        structure, full_text = extract_structure_with_text(Path(paper.storage_path))
        if structure.sections:
            return section_text(full_text, structure.sections[0])[:ABSTRACT_CHARS]
    except Exception:
        logger.exception("category_abstract_failed paper_id=%s", paper.id)
    return ""


def predicted_categories(paper: UploadedPaper) -> dict:
    """The classifier's detailed output for a library paper (cached per paper
    file + title + model)."""
    key = (paper.id, paper.checksum_sha256, paper.title, MODEL_ID)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
    detailed = predict_categories_detailed(paper.title, _abstract(paper))
    if detailed["available"]:
        with _cache_lock:
            _cache[key] = detailed
    return detailed


def annotate_external(results: list) -> list[dict]:
    """Classify external papers (search results, recommendation candidates) in
    one batch, set each one's `predicted_categories` for display and return the
    detailed outputs (same order) for scoring."""
    from app.schemas.paper import CategoryPredictions
    from app.services.classification_service import predict_detailed_batch

    detailed = predict_detailed_batch([(r.title or "", r.abstract or "") for r in results])
    for result, d in zip(results, detailed):
        result.predicted_categories = CategoryPredictions(**as_display(d)) if d["available"] else None
    return detailed


def paper_categories(paper: UploadedPaper) -> dict:
    """GET /papers/{id}/categories: primary + also relevant, display-ready."""
    return {
        "version": MODEL_ID,
        **as_display(predicted_categories(paper)),
        "arxiv_categories": (paper.paper_metadata or {}).get("categories") or [],
    }
