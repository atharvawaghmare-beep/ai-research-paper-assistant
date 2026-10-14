"""Phase 21: turn the team's reviewed CSVs into the frozen gold data.

    eval/review/questions_review.csv  ->  eval/retrieval/data/questions.jsonl + manifest.json
    eval/review/sections_review.csv   ->  eval/sections/data/gold.json

Every row needs a decision:
  questions: accept | edit | reject   (edit = accept with the edited_* columns filled)
  sections:  accept | edit | reject | add   (add = a heading the draft missed; fill doc, page, level, heading)
and accepted/edited/added rows need a reviewer name.

Validation (the import stops and lists every problem; nothing is written):
- every accepted gold sentence must occur in the paper's text (whitespace,
  line-break hyphens and ligatures ignored) — the gold must be real paper text;
- answerable questions need a gold sentence, not_in_paper questions none;
- accepted section headings need level 1 or 2.
It computes each question's gold section index from where its gold sentence
sits, and records acceptance rates and reviewers in the manifests.

Frozen: if the output files exist the import refuses to run — the gold is
committed once and never rewritten (Phase 21 rule: improve the system, never
the test).

Usage (from backend/):  python eval/review/import_review.py [--questions-only | --sections-only] [--dry-run]
--dry-run validates the reviewed CSVs and prints the problems/summary without writing anything.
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
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(BACKEND))

from retrieval.score import norm  # noqa: E402

PDFS = EVAL / "corpus" / "pdfs"
Q_IN, S_IN = HERE / "questions_review.csv", HERE / "sections_review.csv"
Q_OUT, Q_MANIFEST = EVAL / "retrieval" / "data" / "questions.jsonl", EVAL / "retrieval" / "data" / "manifest.json"
S_OUT = EVAL / "sections" / "data" / "gold.json"
DRY_RUN = "--dry-run" in sys.argv


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def paper_index(key: str):
    """(normalized full text, map normalized position -> full_text offset, structure)."""
    from app.services.paper_structure_service import extract_structure_with_text

    structure, full_text = extract_structure_with_text(PDFS / f"{key}.pdf")
    chars, offsets = [], []
    i = 0
    text = full_text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("−", "-")
    while i < len(text):
        # Same rule as retrieval.score.norm: hyphen + whitespace = line-break hyphen.
        if text[i] == "-" and i + 1 < len(text) and text[i + 1].isspace():
            j = i + 1
            while j < len(text) and text[j].isspace():
                j += 1
            i = j
            continue
        if not text[i].isspace():
            chars.append(text[i].lower())
            offsets.append(i)
        i += 1
    return "".join(chars), offsets, structure


def import_questions(problems: list[str]) -> dict | None:
    rows = read(Q_IN)
    papers: dict[str, tuple] = {}
    out, decisions, reviewers = [], Counter(), Counter()
    for row in rows:
        decision = (row.get("decision") or "").strip().lower()
        decisions[decision or "(blank)"] += 1
        if decision not in ("accept", "edit", "reject"):
            problems.append(f"{row['qid']}: decision must be accept / edit / reject (got {row.get('decision')!r})")
            continue
        if decision == "reject":
            continue
        reviewer = (row.get("reviewer") or "").strip()
        if not reviewer:
            problems.append(f"{row['qid']}: reviewer is empty")
        reviewers[reviewer] += 1
        pick = lambda field: (row.get(f"edited_{field}") or "").strip() or (row.get(field) or "").strip()  # noqa: E731
        item = {
            "qid": row["qid"],
            "doc": row["doc"],
            "split": row["split"],
            "type": row["type"],
            "question": pick("question"),
            "answer": pick("answer"),
            "key_facts": [f.strip() for f in pick("key_facts").split("|") if f.strip()],
            "gold_page": int(pick("gold_page")) if pick("gold_page").isdigit() else None,
            "gold_section": row.get("gold_section") or None,
            "gold_sentence": pick("gold_sentence") or None,
            "gold_page_2": int(row["gold_page_2"]) if (row.get("gold_page_2") or "").isdigit() else None,
            "gold_section_2": row.get("gold_section_2") or None,
            "gold_sentence_2": (row.get("gold_sentence_2") or "").strip() or None,
            "decision": decision,
            "reviewer": reviewer,
        }
        if item["type"] == "not_in_paper":
            item.update(gold_sentence=None, gold_sentence_2=None, gold_page=None, gold_section=None)
        elif not item["gold_sentence"]:
            problems.append(f"{row['qid']}: answerable question without a gold sentence")
            continue
        else:
            if item["doc"] not in papers:
                papers[item["doc"]] = paper_index(item["doc"])
            normalized, offsets, structure = papers[item["doc"]]
            for field in ("gold_sentence", "gold_sentence_2"):
                if not item[field]:
                    continue
                position = normalized.find(norm(item[field]))
                if position < 0:
                    problems.append(f"{row['qid']}: {field} is not in the paper's text: {item[field][:80]!r}")
                elif field == "gold_sentence":
                    from app.services.paper_structure_service import section_index_for_offset

                    item["gold_section_index"] = section_index_for_offset(structure, offsets[position])
                    if item["gold_section_index"] is not None:
                        item["gold_section"] = structure.sections[item["gold_section_index"]].title
        out.append(item)
    if problems:
        return None
    if DRY_RUN:
        return {"would_freeze": len(out), "decisions": dict(decisions), "reviewers": dict(reviewers)}
    Q_OUT.parent.mkdir(parents=True, exist_ok=True)
    with Q_OUT.open("w", encoding="utf-8") as fh:
        for item in sorted(out, key=lambda r: r["qid"]):
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    total = len(rows)
    kept = sum(decisions[d] for d in ("accept", "edit"))
    manifest = {
        "frozen": time.strftime("%Y-%m-%d"),
        "source_csv_sha256": hashlib.sha256(Q_IN.read_bytes()).hexdigest(),
        "candidates": total,
        "decisions": dict(decisions),
        "acceptance_rate": kept / total if total else 0.0,
        "edit_rate_of_kept": decisions["edit"] / kept if kept else 0.0,
        "reviewers": dict(reviewers),
        "split_papers": json.loads((EVAL / "retrieval" / "split.json").read_text(encoding="utf-8")),
        "counts": {
            split: dict(Counter(r["type"] for r in out if r["split"] == split)) for split in ("dev", "test")
        },
        "not_in_paper_share": {
            split: (sum(r["type"] == "not_in_paper" for r in out if r["split"] == split) / max(1, sum(r["split"] == split for r in out)))
            for split in ("dev", "test")
        },
    }
    Q_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def import_sections(problems: list[str]) -> dict | None:
    rows = read(S_IN)
    gold: dict[str, dict] = {}
    decisions, reviewers = Counter(), Counter()
    for n, row in enumerate(rows, start=2):
        decision = (row.get("decision") or "").strip().lower()
        decisions[decision or "(blank)"] += 1
        if decision not in ("accept", "edit", "reject", "add"):
            problems.append(f"sections row {n} ({row.get('doc')} p{row.get('page')} {row.get('heading', '')[:30]!r}): decision must be accept / edit / reject / add")
            continue
        if decision == "reject":
            continue
        reviewer = (row.get("reviewer") or "").strip()
        if not reviewer:
            problems.append(f"sections row {n}: reviewer is empty")
        reviewers[reviewer] += 1
        heading = (row.get("edited_heading") or "").strip() or (row.get("heading") or "").strip()
        level = (row.get("edited_level") or "").strip() or (row.get("level") or "").strip()
        if level not in ("1", "2"):
            problems.append(f"sections row {n} ({row['doc']} {heading[:30]!r}): level must be 1 or 2")
            continue
        page = int(row["page"]) if (row.get("page") or "").isdigit() else None
        line = int(row["line"]) if (row.get("line") or "").isdigit() else None
        gold.setdefault(row["doc"], {"headings": []})["headings"].append({"page": page, "line": line, "level": int(level), "heading": heading})
    if problems:
        return None
    if DRY_RUN:
        return {"would_freeze_documents": len(gold), "headings": sum(len(d["headings"]) for d in gold.values()), "decisions": dict(decisions)}
    for doc in gold.values():
        doc["headings"].sort(key=lambda h: (h["page"] or 0, h["line"] if h["line"] is not None else 0))
    S_OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frozen": time.strftime("%Y-%m-%d"),
        "source_csv_sha256": hashlib.sha256(S_IN.read_bytes()).hexdigest(),
        "scope": "main-text headings up to (not including) References/Bibliography/Appendix; level 1 = section/chapter, level 2 = subsection; slides: titles of slides where a new topic starts",
        "decisions": dict(decisions),
        "reviewers": dict(reviewers),
        "documents": gold,
    }
    S_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"documents": len(gold), "headings": sum(len(d["headings"]) for d in gold.values()), "decisions": dict(decisions)}


def main() -> int:
    do_q = "--sections-only" not in sys.argv
    do_s = "--questions-only" not in sys.argv
    for path, flag in ((Q_OUT, do_q), (S_OUT, do_s)):
        if flag and path.exists() and not DRY_RUN:
            print(f"{path} already exists — the gold is frozen; refusing to overwrite.", file=sys.stderr)
            return 1
    problems: list[str] = []
    results = {}
    if do_q:
        results["questions"] = import_questions(problems)
    if do_s:
        results["sections"] = import_sections(problems)
    if problems:
        print(f"{len(problems)} problem(s) — nothing was written:")
        for p in problems:
            print("  -", p)
        return 1
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
