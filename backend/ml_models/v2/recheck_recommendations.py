"""Phase 27: re-check the recommendation score normalization and the alert
threshold (NOTIFICATION_SCORE_THRESHOLD = 0.35) with v1 vs v2 scores, on the
dev split (2023 papers) — the setting is only changed by the project owner,
with this result recorded.

Simulation (fixed seed): 300 libraries, each 6 dev papers that share a random
"focus" category plus 2 random dev papers (noise); the interest profile is
built from their arXiv categories exactly like recommendation_service
(weights normalized). 60 candidate papers per library (other dev papers);
a candidate is relevant if it truly carries the library's focus category.
Candidate score = recommendation_service's formula with the classifier's
scores: sum over the profile's top-3 categories of profile weight x score,
divided by those categories' weight mass.

Reports, for v1 and v2: score percentiles, and alert precision / recall / F1 /
alert rate at 0.35; for v2 also the threshold giving v1's alert rate at 0.35
and the F1-optimal threshold.

Usage (from backend/):  python ml_models/v2/recheck_recommendations.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "eval"))
from classifier.score import CATEGORIES, load_split, load_texts, v2_predictor  # noqa: E402

THRESHOLD = 0.35


def simulate(scores: np.ndarray, rows: list[dict], seed: int = 27) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    by_cat = {c: [i for i, r in enumerate(rows) if c in r["labels"]] for c in CATEGORIES}
    out_scores, out_relevant = [], []
    for _ in range(300):
        focus = rng.choice([c for c in CATEGORIES if len(by_cat[c]) >= 50])
        library = rng.sample(by_cat[focus], 6) + rng.sample(range(len(rows)), 2)
        profile = Counter()
        for i in library:
            for c in rows[i]["labels"]:
                profile[c] += 1
        total = sum(profile.values())
        weights = {c: n / total for c, n in profile.most_common()}
        top = list(weights)[:3]
        top_weight = sum(weights[c] for c in top)
        pool = [i for i in range(len(rows)) if i not in set(library)]
        for i in rng.sample(pool, 60):
            s = sum(weights[c] * scores[i, CATEGORIES.index(c)] for c in top) / top_weight
            out_scores.append(s)
            out_relevant.append(focus in rows[i]["labels"])
    return np.array(out_scores), np.array(out_relevant)


def at(threshold: float, s: np.ndarray, rel: np.ndarray) -> dict:
    alert = s >= threshold
    tp, fp, fn = (alert & rel).sum(), (alert & ~rel).sum(), (~alert & rel).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": round(float(threshold), 3), "precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(2 * p * r / (p + r)) if p + r else 0.0, 3), "alert_rate": round(float(alert.mean()), 3)}


RECORD = BACKEND / "ml_models" / "v2" / "recommendation_recheck.json"  # v1 vs v2, 2026-10-15 — a record, never overwritten
CURRENT = BACKEND / "ml_models" / "v2" / "recommendation_recheck_current.json"


def main() -> int:
    """Re-check the app's classifier (v2). v1 was removed from the app on
    2026-10-17, so its numbers come from the recorded RECORD file."""
    rows = load_split("dev")
    texts = load_texts("dev", rows)
    predictor = v2_predictor()
    if predictor is None:
        print("ml_models/category_classifier_v2.joblib not found", file=sys.stderr)
        return 1
    s, rel = simulate(predictor(texts).label_scores, rows)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    entry = {
        "score_percentiles": {f"p{q}": round(float(np.percentile(s, q)), 3) for q in (10, 50, 75, 90, 99)},
        "max_score": round(float(s.max()), 3),
        "at_0.35": at(THRESHOLD, s, rel),
        "at_0.50": at(0.50, s, rel),
        "f1_optimal": max((at(t, s, rel) for t in grid), key=lambda x: x["f1"]),
    }
    record = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {}
    if "v1" in record:
        target_rate = record["v1"]["at_0.35"]["alert_rate"]
        entry["same_alert_rate_as_v1_record"] = min((at(t, s, rel) for t in grid), key=lambda x: abs(x["alert_rate"] - target_rate))
    report = {"v2": entry, "v1_recorded": record.get("v1")}
    print(json.dumps(report, indent=1))
    CURRENT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
