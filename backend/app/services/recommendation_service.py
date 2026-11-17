from __future__ import annotations

from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import Settings, get_settings
from app.models.uploaded_paper import UploadedPaper
from app.models.user import User
from app.schemas.paper import ExternalPaperResult
from app.services import external_paper_service
from app.services.classification_service import get_classification_service
from app.services.paper_category_service import annotate_external, predicted_categories
from app.services.external_paper_service import ARXIV_CATEGORIES


def _paper_categories(paper: UploadedPaper) -> list[str]:
    metadata = paper.paper_metadata or {}
    categories = metadata.get("categories", [])
    return [category for category in categories if category in ARXIV_CATEGORIES]


def build_interest_profile(papers: list[UploadedPaper]) -> dict[str, float]:
    """Aggregates paper categories with a modest view recency weight.

    Papers without arXiv category metadata (manual uploads, pre-Phase-14
    imports) are classified from their title + abstract (paper_category_service:
    the same prediction the paper page shows): their primary and also-relevant
    categories count with their calibrated probability — an expected label count,
    where an arXiv-labelled paper's own categories count 1 each — so every paper
    in the library contributes rather than silently dropping out.
    """
    profile: Counter[str] = Counter()
    for paper in papers:
        weight = 2.0 if paper.last_viewed_at is not None else 1.0
        categories = _paper_categories(paper)
        if categories:
            for category in categories:
                profile[category] += weight
            continue
        detailed = predicted_categories(paper)
        if not detailed["available"]:
            continue
        chosen = [detailed["primary"][0], *(c for c, _ in detailed["also_relevant"])]
        for category in chosen:
            profile[category] += weight * detailed["scores"].get(category, 0.0)

    total = sum(profile.values())
    if not total:
        return {}
    return {category: round(score / total, 4) for category, score in profile.most_common()}


def get_recommendations(
    db: Session,
    current_user: User,
    *,
    limit: int = 10,
    settings: Settings | None = None,
) -> tuple[list[ExternalPaperResult], dict[str, float], list[str], str | None]:
    settings = settings or get_settings()
    papers = list(
        db.scalars(select(UploadedPaper).where(UploadedPaper.user_id == current_user.id))
    )
    interest_profile = build_interest_profile(papers)
    if not interest_profile:
        return [], {}, [], "Import or view papers with arXiv categories to build recommendations."

    top_categories = list(interest_profile)[:3]
    # Scores are normalized by the weight mass of the categories actually
    # queried, so a score reads as "weighted classifier confidence on the
    # categories you care about" in [0, 1] whether the library spans 2
    # categories or 6. Without this, a broader profile (weights 0.25/0.25/0.17
    # instead of 0.33 x 3) silently capped every score at ~0.67 and the
    # notification threshold (0.35) became unreachable.
    top_weight = sum(interest_profile[category] for category in top_categories) or 1.0
    candidates, warnings = external_paper_service.search_recent_category_papers(
        top_categories,
        min(max(limit * 4, 20), 50),
        settings,
    )
    imported_ids = {
        (metadata.get("source", "").removesuffix("-import"), metadata.get("external_id"))
        for paper in papers
        if (metadata := (paper.paper_metadata or {})).get("external_id")
    }

    # One batch for all candidates: the classifier's calibrated probability for
    # each of the 9 categories (ranking) and its primary / also-relevant view
    # (shown on the card). A topic counts as "matched" when the candidate's
    # probability passes that category's own tuned threshold.
    candidates = [c for c in candidates if (c.source, c.external_id) not in imported_ids]
    thresholds = get_classification_service().thresholds
    scored: list[ExternalPaperResult] = []
    for candidate, detailed in zip(candidates, annotate_external(candidates)):
        category_scores = detailed["scores"]
        score = (
            sum(interest_profile.get(category, 0.0) * category_scores.get(category, 0.0) for category in top_categories)
            / top_weight
        )
        if score <= 0:
            continue
        candidate.recommendation_score = round(score, 4)
        candidate.matched_categories = [
            category for category in top_categories if category_scores.get(category, 0.0) >= thresholds.get(category, 1.0)
        ]
        scored.append(candidate)

    scored.sort(key=lambda paper: paper.recommendation_score or 0.0, reverse=True)
    return scored[:limit], interest_profile, warnings, None

# --- Stable recommendations for the dashboard ---------------------------------
# get_recommendations() above is live (the alert job needs newly published
# papers). The dashboard instead shows a snapshot per library composition:
# the same library gives the same set — on reload, on Refresh, after a restart —
# and a new set is built only when papers that add or remove categories are
# inserted or deleted.

SNAPSHOT_POOL = 50  # candidates kept per snapshot, best first (imports are backfilled from it)
SNAPSHOTS_KEPT = 10  # recent library compositions remembered per user


def _library_categories(paper: UploadedPaper) -> tuple[str, ...]:
    """A paper's categories for the library fingerprint: its arXiv labels, or
    the classifier's primary + also-relevant categories when it has none."""
    categories = _paper_categories(paper)
    if categories:
        return tuple(sorted(set(categories)))
    detailed = predicted_categories(paper)
    if not detailed["available"]:
        return ()
    return tuple(sorted({detailed["primary"][0], *(c for c, _ in detailed["also_relevant"])}))


def library_signature(papers: list[UploadedPaper]) -> str:
    """Fingerprint of the categories present in the library (not of view
    counts, titles or how many papers share a category): adding a paper whose
    categories the library already covers keeps the recommendations; a paper
    that introduces a category, or deleting the last paper of one, changes them."""
    import hashlib
    import json

    from app.services.classification_service import MODEL_ID

    present = sorted({category for p in papers for category in _library_categories(p)})
    return hashlib.sha256(json.dumps([MODEL_ID, present]).encode("utf-8")).hexdigest()


def get_stable_recommendations(
    db: Session,
    current_user: User,
    *,
    limit: int = 10,
    refresh: bool = False,
    settings: Settings | None = None,
) -> dict:
    """{"recommendations", "interest_profile", "warnings", "message",
    "library_changed", "generated_at", "note"} for the dashboard.

    The stored snapshot for the library's current signature is returned when
    there is one — also when `refresh` is set, since an unchanged library must
    give an unchanged set; otherwise a new snapshot is computed from live arXiv
    candidates and stored. Papers already imported are left out at serve time
    (the next-best ones move up, nothing else reshuffles)."""
    from datetime import datetime, timezone

    from app.models.recommendation_snapshot import RecommendationSnapshot

    settings = settings or get_settings()
    papers = list(db.scalars(select(UploadedPaper).where(UploadedPaper.user_id == current_user.id)))
    signature = library_signature(papers)
    snapshot = db.scalar(
        select(RecommendationSnapshot).where(RecommendationSnapshot.user_id == current_user.id, RecommendationSnapshot.library_signature == signature)
    )
    latest = db.scalar(
        select(RecommendationSnapshot).where(RecommendationSnapshot.user_id == current_user.id).order_by(RecommendationSnapshot.last_used_at.desc()).limit(1)
    )
    library_changed = latest is None or latest.library_signature != signature
    warnings: list[str] = []
    message = None
    if snapshot is None:
        ranked, profile, warnings, message = get_recommendations(db, current_user, limit=SNAPSHOT_POOL, settings=settings)
        if message is not None or not ranked:
            # Nothing to recommend yet (empty profile, or arXiv unavailable):
            # don't store an empty set — the next request tries again.
            return {"recommendations": [], "interest_profile": profile, "warnings": warnings, "message": message,
                    "library_changed": library_changed, "generated_at": None, "note": None}
        snapshot = RecommendationSnapshot(
            user_id=current_user.id,
            library_signature=signature,
            interest_profile=profile,
            items=[r.model_dump(mode="json") for r in ranked],
        )
        db.add(snapshot)
        note = "New recommendations for your library's current topics." if latest is not None else None
    else:
        note = (
            "Your library's topics haven't changed, so these are the same recommendations."
            if refresh and not library_changed
            else ("Recommendations for this library composition (shown before)." if library_changed else None)
        )
    snapshot.last_used_at = datetime.now(timezone.utc)
    db.commit()
    # Keep only the most recent compositions.
    old = list(
        db.scalars(
            select(RecommendationSnapshot).where(RecommendationSnapshot.user_id == current_user.id)
            .order_by(RecommendationSnapshot.last_used_at.desc()).offset(SNAPSHOTS_KEPT)
        )
    )
    for row in old:
        db.delete(row)
    if old:
        db.commit()

    imported_ids = {
        (metadata.get("source", "").removesuffix("-import"), metadata.get("external_id"))
        for paper in papers
        if (metadata := (paper.paper_metadata or {})).get("external_id")
    }
    items = [ExternalPaperResult(**item) for item in snapshot.items]
    items = [r for r in items if (r.source, r.external_id) not in imported_ids][:limit]
    return {
        "recommendations": items,
        # JSONB does not keep key order; the dashboard shows the top topics first.
        "interest_profile": dict(sorted(snapshot.interest_profile.items(), key=lambda kv: (-kv[1], kv[0]))),
        "warnings": warnings,
        "message": None,
        "library_changed": library_changed,
        "generated_at": snapshot.created_at,
        "note": note,
    }
