"""Phase 21 classifier benchmark: build the frozen temporal splits.

Streams the arXiv metadata snapshot once and writes

    eval/classifier/data/dev.jsonl    papers first submitted in 2023      (validation)
    eval/classifier/data/test.jsonl   papers first submitted in 2024-2025 (test)
    eval/classifier/data/manifest.json

Each line holds only `id`, `year`, `labels` (the paper's categories among the
9 the app classifies), `primary` (the paper's first-listed category, which may
be outside the 9) — never the text, which stays in the snapshot (and in a
local, gitignored cache written by the scorer).

Rules (Phase 21 design): papers deduplicated by id; a paper is eligible if at
least one of its categories is one of the 9; year = year of its first version
(v1 `created`); each split is a uniform random sample (fixed seed) of the
eligible papers of its years. Training data for Phase 27 comes only from
papers first submitted <= 2022, so no train/test overlap is possible by
construction.

It also reproduces how the v1 classifier picked its 100k training papers
(training_script_local_sampled.py: the first eligible records in file order,
40% multi-label / 60% single-label) and reports how many of them are in
dev/test, so the baseline is known to be leak-free.

Usage (from backend/):  python eval/classifier/build_split.py
Run once; the output is committed and must not be regenerated or edited.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from email.utils import parsedate_to_datetime
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
SNAPSHOT = BACKEND / "ml_models" / "data" / "arxiv-metadata-oai-snapshot.json"
OUT = Path(__file__).resolve().parent / "data"
CATEGORIES = ["cs.LG", "cs.AI", "cs.CV", "cs.CL", "cs.RO", "cs.NE", "cs.IR", "cs.CR", "stat.ML"]
TARGETS = set(CATEGORIES)
SEED = 20261014
SPLITS = {"dev": {2023}, "test": {2024, 2025}}
SAMPLE_SIZE = 20_000
V1_SAMPLE, V1_MULTI = 100_000, 40_000


def first_version_year(record: dict) -> int | None:
    versions = record.get("versions") or []
    if versions and versions[0].get("created"):
        try:
            return parsedate_to_datetime(versions[0]["created"]).year
        except (TypeError, ValueError):
            pass
    update = record.get("update_date") or ""
    return int(update[:4]) if update[:4].isdigit() else None


def main() -> int:
    if any((OUT / f"{name}.jsonl").exists() for name in SPLITS):
        print("Splits already exist — they are frozen; refusing to overwrite.", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    digest = hashlib.sha256()
    pools: dict[str, list[dict]] = {name: [] for name in SPLITS}
    seen: set[str] = set()
    v1_ids: list[str] = []
    v1_multi = v1_single = 0
    eligible_by_year: dict[int, int] = {}
    total = duplicates = 0
    with SNAPSHOT.open("rb") as fh:
        for raw in fh:
            digest.update(raw)
            total += 1
            record = json.loads(raw)
            categories = (record.get("categories") or "").split()
            labels = [c for c in CATEGORIES if c in categories]
            if not labels:
                continue
            # v1's selection, reproduced in file order (its "multi" counts all categories).
            if len(v1_ids) < V1_SAMPLE:
                if len(categories) > 1 and v1_multi < V1_MULTI:
                    v1_ids.append(record["id"])
                    v1_multi += 1
                elif len(categories) <= 1 and v1_single < V1_SAMPLE - V1_MULTI:
                    v1_ids.append(record["id"])
                    v1_single += 1
            if record["id"] in seen:
                duplicates += 1
                continue
            seen.add(record["id"])
            year = first_version_year(record)
            if year is None:
                continue
            eligible_by_year[year] = eligible_by_year.get(year, 0) + 1
            for name, years in SPLITS.items():
                if year in years:
                    pools[name].append({"id": record["id"], "year": year, "labels": labels, "primary": categories[0]})
            if total % 500_000 == 0:
                print(f"  {total:,} records read ({time.perf_counter() - started:.0f}s)", flush=True)

    rng = random.Random(SEED)
    manifest = {
        "created": time.strftime("%Y-%m-%d"),
        "snapshot": {"file": str(SNAPSHOT.relative_to(BACKEND)), "bytes": SNAPSHOT.stat().st_size, "sha256": digest.hexdigest(), "records": total},
        "categories": CATEGORIES,
        "seed": SEED,
        "eligibility": "at least one of the 9 categories; deduplicated by id; year = first version's creation year",
        "duplicate_ids_skipped": duplicates,
        "eligible_by_year": dict(sorted(eligible_by_year.items())),
        "splits": {},
        "v1_training_sample": {"size": len(v1_ids), "first_id": v1_ids[0], "last_id": v1_ids[-1]},
    }
    v1_set = set(v1_ids)
    for name, pool in pools.items():
        sample = rng.sample(pool, min(SAMPLE_SIZE, len(pool)))
        sample.sort(key=lambda r: r["id"])
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for row in sample:
                out.write(json.dumps(row) + "\n")
        label_counts = {c: sum(c in r["labels"] for r in sample) for c in CATEGORIES}
        manifest["splits"][name] = {
            "years": sorted(SPLITS[name]),
            "eligible": len(pool),
            "sampled": len(sample),
            "primary_in_9": sum(r["primary"] in TARGETS for r in sample),
            "multi_label": sum(len(r["labels"]) > 1 for r in sample),
            "label_counts": label_counts,
            "overlap_with_v1_training_sample": len(v1_set.intersection(r["id"] for r in sample)),
        }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"done in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
