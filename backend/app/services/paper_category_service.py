"""Phase 27: the predicted arXiv categories of a paper in the library, from
the active classifier (CLASSIFIER_VERSION) — shown under the paper's title.

The text classified is the paper's title plus its abstract: the arXiv
abstract stored at import time when there is one, otherwise the text of the
paper's first detected section (usually its Abstract)."""

from __future__ import annotations

import logging
from pathlib import Path

from app.models.uploaded_paper import UploadedPaper
from app.services.classification_service import ARXIV_CATEGORIES, predict_categories_detailed

logger = logging.getLogger(__name__)
ABSTRACT_CHARS = 2000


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


def paper_categories(paper: UploadedPaper) -> dict:
    detailed = predict_categories_detailed(paper.title, _abstract(paper))

    def item(pair):
        category, probability = pair
        return {"category": category, "name": ARXIV_CATEGORIES.get(category, category), "probability": round(probability, 4)}

    return {
        "version": detailed["version"],
        "available": detailed["available"],
        "calibrated": detailed["calibrated"],
        "primary": item(detailed["primary"]) if detailed["primary"] else None,
        "also_relevant": [item(p) for p in detailed["also_relevant"]],
        "arxiv_categories": (paper.paper_metadata or {}).get("categories") or [],
    }
