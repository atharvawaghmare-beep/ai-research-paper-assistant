"""Freeze gold v2: gold_v2/repaired.csv -> gold_v2/data/questions.jsonl + manifest.json.

    python eval/gold_v2/import_v2.py

repaired.csv is the repaired copy of source.csv (same columns:
paper,split,type,question,answer,key_facts,page,section,gold_sentence,page_2,
gold_sentence_2; extra columns such as a repair note are kept in the manifest
only). source.csv is never read for content and never changed.

Refuses to run (nothing is written) when
- the frozen v2 files already exist — gold v2 is frozen once, like v1;
- validate_v2.py reports any problem in repaired.csv (its report is written to
  gold_v2/repaired_validation_report.csv);
- a paper's split differs from v1's (eval/retrieval/split.json), a type is
  unknown, or a question is duplicated within a paper.
Each question's gold section index is computed from where its gold sentence
sits in the paper (same structure service as v1), and the manifest records the
SHA-256 of repaired.csv and source.csv, counts and the not-in-paper share.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
BACKEND = EVAL.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BACKEND))

from validate_v2 import PDFS, normalize_with_offsets, read_rows, split_facts, validate, write_report  # noqa: E402

REPAIRED = HERE / "repaired.csv"
SOURCE = HERE / "source.csv"
OUT_DIR = HERE / "data"
QUESTIONS = OUT_DIR / "questions.jsonl"
MANIFEST = OUT_DIR / "manifest.json"
TYPES = {"factual_number", "method_definition", "table_value", "figure_caption", "paraphrase", "section_scoped", "typo", "multi_hop", "not_in_paper"}
CORE = ["paper", "split", "type", "question", "answer", "key_facts", "page", "section", "gold_sentence", "page_2", "gold_sentence_2"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def section_locator(paper: str):
    """f(sentence) -> section index of the paper's structure where it starts (or None)."""
    from app.services.paper_structure_service import extract_structure_with_text, section_index_for_offset

    structure, full_text = extract_structure_with_text(PDFS / f"{paper}.pdf")
    normalized, offsets = normalize_with_offsets(full_text)

    def locate(sentence: str):
        target, _ = normalize_with_offsets(sentence)
        at = normalized.find(target) if target else -1
        if at < 0:
            return None, None
        index = section_index_for_offset(structure, offsets[at])
        return index, (structure.sections[index].title if index is not None else None)

    return locate


def main() -> int:
    if QUESTIONS.exists() or MANIFEST.exists():
        print(f"{OUT_DIR} already holds a frozen gold v2 — refusing to overwrite.", file=sys.stderr)
        return 1
    if not REPAIRED.exists():
        print(f"{REPAIRED} not found — the repaired copy of source.csv comes first.", file=sys.stderr)
        return 1
    rows = read_rows(REPAIRED)
    missing_cols = [c for c in CORE if rows and c not in rows[0]]
    if missing_cols:
        print(f"repaired.csv lacks columns: {missing_cols}", file=sys.stderr)
        return 1

    report = HERE / "repaired_validation_report.csv"
    problems = validate(REPAIRED)
    write_report(problems, report)
    split_rule = json.loads((EVAL / "retrieval" / "split.json").read_text(encoding="utf-8"))
    expected_split = {p: s for s in ("dev", "test") for p in split_rule[s]}
    other = []
    seen = set()
    for n, row in enumerate(rows, start=1):
        paper, split, kind = row["paper"].strip(), row["split"].strip(), row["type"].strip()
        if expected_split.get(paper) != split:
            other.append(f"row {n}: {paper} is {expected_split.get(paper)!r} in v1's split, not {split!r}")
        if kind not in TYPES:
            other.append(f"row {n}: unknown type {kind!r}")
        key = (paper, " ".join(row["question"].lower().split()))
        if key in seen:
            other.append(f"row {n}: duplicate question in {paper}")
        seen.add(key)
    if problems or other:
        print(f"repaired.csv is not ready — nothing was written. {len(problems)} validator problem row(s) (see {report.name}); {len(other)} other problem(s):")
        for line in other:
            print("  -", line)
        return 1

    locators: dict[str, object] = {}
    numbers: Counter = Counter()
    items = []
    for row in rows:
        paper = row["paper"].strip()
        numbers[paper] += 1
        answerable = row["type"].strip() != "not_in_paper"
        item = {
            "qid": f"v2-{paper}-{numbers[paper]:02d}",
            "doc": paper,
            "split": row["split"].strip(),
            "type": row["type"].strip(),
            "question": row["question"].strip(),
            "answer": row["answer"].strip() or None,
            "key_facts": split_facts(row["key_facts"]),
            "gold_page": int(row["page"]) if answerable else None,
            "gold_section": row["section"].strip() or None,
            "gold_sentence": row["gold_sentence"].strip() or None,
            "gold_page_2": int(row["page_2"]) if row["page_2"].strip() else None,
            "gold_section_2": None,
            "gold_sentence_2": row["gold_sentence_2"].strip() or None,
            "gold_version": "v2",
        }
        if answerable:
            if paper not in locators:
                locators[paper] = section_locator(paper)
            index, title = locators[paper](item["gold_sentence"])
            item["gold_section_index"] = index
            if title:
                item["gold_section_structure"] = title  # the app's section title; the CSV's own label stays in gold_section
            if item["gold_sentence_2"]:
                item["gold_section_index_2"] = locators[paper](item["gold_sentence_2"])[0]
        items.append(item)

    OUT_DIR.mkdir(exist_ok=True)
    with QUESTIONS.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    extra_cols = sorted(set(rows[0]) - set(CORE)) if rows else []
    manifest = {
        "gold_version": "v2",
        "frozen": time.strftime("%Y-%m-%d"),
        "repaired_csv_sha256": sha256(REPAIRED),
        "source_csv_sha256": sha256(SOURCE) if SOURCE.exists() else None,
        "questions": len(items),
        "validator": "validate_v2.py: 0 problems at freeze time",
        "split_papers": split_rule,
        "counts": {s: dict(Counter(i["type"] for i in items if i["split"] == s)) for s in ("dev", "test")},
        "not_in_paper_share": {s: sum(i["type"] == "not_in_paper" for i in items if i["split"] == s) / max(1, sum(i["split"] == s for i in items)) for s in ("dev", "test")},
        "extra_columns_in_repaired_csv": extra_cols,
        "provenance": "questions written by a team member with an external AI (gold_v2/README.md); repaired and frozen as recorded in git history",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"froze {len(items)} questions -> {QUESTIONS.relative_to(EVAL)} + {MANIFEST.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
