"""Phase 21 section-detection benchmark: score paper_structure_service against
the reviewed gold contents (eval/sections/data/gold.json, built from the
team's review by eval/review/import_review.py).

Per document: the detector's headings (sections, plus subsections that have a
located span) are matched one-to-one to gold headings — same normalized title
(numbering and punctuation ignored; fuzzy ratio >= 0.85) on the same page
(+-1). Reported: heading precision / recall / F1 at level 1 (sections) and at
all levels, and boundary accuracy = share of matched headings whose detected
start line is within one line of the gold line. 95% CIs by bootstrap over
documents (micro-averaged counts within each resample).
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
BACKEND = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(BACKEND))

from common.stats import bootstrap_ci  # noqa: E402

GOLD = HERE / "data" / "gold.json"
PDFS = EVAL / "corpus" / "pdfs"
MATCH_RATIO = 0.85


def norm_title(text: str) -> str:
    text = re.sub(r"^\s*(slides?\s+\d+(-\d+)?:?|chapter\s+\d+|[\dIVXLC]+(\.\d+)*\.?|[A-Z]\.)\s+", "", text.strip(), flags=re.I)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def detect(pdf: Path, structure_fn) -> list[dict]:
    """The detector's headings as (title, level, page, line)."""
    structure, full_text = structure_fn(pdf)
    import pymupdf

    from app.services.chunking_service import PAGE_SEPARATOR, page_plain_text

    with pymupdf.open(pdf) as doc:
        page_texts = [page_plain_text(p) for p in doc]
    starts, cursor = [], 0
    for text in page_texts:
        starts.append(cursor)
        cursor += len(text) + len(PAGE_SEPARATOR)

    def where(offset: int) -> tuple[int, int]:
        page = max(i for i, s in enumerate(starts) if s <= offset)
        return page + 1, full_text[starts[page] : offset].count("\n")

    found = []
    for section in structure.sections:
        page, line = where(section.char_start)
        found.append({"title": section.title, "level": 1, "page": page, "line": line})
        for title, span in zip(section.subsections, section.subsection_spans or []):
            page, line = where(span[0])
            found.append({"title": title, "level": 2, "page": page, "line": line})
        if not section.subsection_spans:
            for title in section.subsections:
                found.append({"title": title, "level": 2, "page": None, "line": None})
    return found


def match(detected: list[dict], gold: list[dict]) -> list[tuple[dict, dict]]:
    pairs, used = [], set()
    for d in detected:
        best, best_ratio = None, 0.0
        for gi, g in enumerate(gold):
            if gi in used or (d["page"] is not None and g["page"] is not None and abs(d["page"] - g["page"]) > 1):
                continue
            ratio = difflib.SequenceMatcher(None, norm_title(d["title"]), norm_title(g["heading"])).ratio()
            if ratio > best_ratio:
                best, best_ratio = gi, ratio
        if best is not None and best_ratio >= MATCH_RATIO:
            used.add(best)
            pairs.append((d, gold[best]))
    return pairs


def score(split: str | None, structure_fn, name: str) -> dict:
    gold_all = json.loads(GOLD.read_text(encoding="utf-8"))
    docs = sorted(gold_all["documents"])
    rows = []
    for key in docs:
        gold = gold_all["documents"][key]["headings"]
        detected = detect(PDFS / f"{key}.pdf", structure_fn)
        row = {"doc": key}
        for scope, levels in (("level1", {1}), ("all", {1, 2})):
            g = [h for h in gold if h["level"] in levels]
            d = [h for h in detected if h["level"] in levels]
            pairs = match(d, g)
            boundary = [p for p in pairs if p[0]["line"] is not None and p[1]["line"] is not None and p[0]["page"] == p[1]["page"]]
            row[scope] = {
                "tp": len(pairs),
                "detected": len(d),
                "gold": len(g),
                "boundary_ok": sum(abs(a["line"] - b["line"]) <= 1 for a, b in boundary),
                "boundary_n": len(boundary),
            }
        rows.append(row)

    def prf(scope: str, idx) -> tuple[float, float, float, float]:
        tp = sum(rows[i][scope]["tp"] for i in idx)
        det = sum(rows[i][scope]["detected"] for i in idx)
        gold = sum(rows[i][scope]["gold"] for i in idx)
        bok = sum(rows[i][scope]["boundary_ok"] for i in idx)
        bn = sum(rows[i][scope]["boundary_n"] for i in idx)
        p = tp / det if det else 0.0
        r = tp / gold if gold else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f, (bok / bn if bn else float("nan"))

    result = {"benchmark": "sections", "system": name, "documents": len(rows), "per_document": rows}
    all_idx = np.arange(len(rows))
    for scope in ("level1", "all"):
        for k, label in enumerate(("precision", "recall", "f1", "boundary_accuracy")):
            value = prf(scope, all_idx)[k]
            lo, hi = bootstrap_ci(len(rows), lambda idx, s=scope, k=k: prf(s, idx)[k])
            result[f"{scope}_{label}"] = {"value": value, "ci95": [lo, hi], "n": len(rows)}
    return result


def v1_structure():
    from app.services.paper_structure_service import extract_structure_with_text

    return extract_structure_with_text


if __name__ == "__main__":
    out = score(None, v1_structure(), "v1")
    print(json.dumps({k: v for k, v in out.items() if k != "per_document"}, indent=1))
