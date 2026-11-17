"""Phase 27 (classifier v2): build the training and calibration sets.

From the local arXiv snapshot (same eligibility as the Phase 21 benchmark: at
least one of the 9 categories, deduplicated by id, year = first version):

    train.jsonl  papers first submitted <= 2022 (random sample, cap 400,000)
    cal.jsonl    20,000 papers from 2023 that are NOT in the frozen dev split —
                 used only to fit per-label thresholds and calibration, so the
                 dev split stays an honest model-selection set and test is untouched

Each line: id, year, labels (of the 9), primary (first-listed category), text
(title + abstract, the v1 format). Output goes to ml_models/data/v2/ (gitignored).

Usage (from backend/):  python ml_models/v2/prepare_data.py
"""

from __future__ import annotations

import json
import random
import sys
from email.utils import parsedate_to_datetime
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
SNAPSHOT = BACKEND / "ml_models" / "data" / "arxiv-metadata-oai-snapshot.json"
OUT = BACKEND / "ml_models" / "data" / "v2"
FROZEN = BACKEND / "eval" / "classifier" / "data"
CATEGORIES = ["cs.LG", "cs.AI", "cs.CV", "cs.CL", "cs.RO", "cs.NE", "cs.IR", "cs.CR", "stat.ML"]
SEED = 27
TRAIN_CAP, CAL_SIZE = 400_000, 20_000


def year_of(record: dict) -> int | None:
    versions = record.get("versions") or []
    if versions and versions[0].get("created"):
        try:
            return parsedate_to_datetime(versions[0]["created"]).year
        except (TypeError, ValueError):
            pass
    update = record.get("update_date") or ""
    return int(update[:4]) if update[:4].isdigit() else None


def main() -> int:
    frozen = {json.loads(line)["id"] for split in ("dev", "test") for line in (FROZEN / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()}
    train, cal_pool, seen = [], [], set()
    with SNAPSHOT.open("rb") as fh:
        for raw in fh:
            record = json.loads(raw)
            categories = (record.get("categories") or "").split()
            labels = [c for c in CATEGORIES if c in categories]
            if not labels or record["id"] in seen or record["id"] in frozen:
                continue
            seen.add(record["id"])
            year = year_of(record)
            if year is None or year > 2023:
                continue
            row = {
                "id": record["id"],
                "year": year,
                "labels": labels,
                "primary": categories[0],
                "text": f"{record.get('title') or ''}\n{record.get('abstract') or ''}",
            }
            (train if year <= 2022 else cal_pool).append(row)
    rng = random.Random(SEED)
    if len(train) > TRAIN_CAP:
        train = rng.sample(train, TRAIN_CAP)
    cal = rng.sample(cal_pool, min(CAL_SIZE, len(cal_pool)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("cal", cal)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row) + "\n")
    print(f"train {len(train):,} (<= 2022), cal {len(cal):,} (2023, disjoint from dev/test); frozen ids excluded: {len(frozen):,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
