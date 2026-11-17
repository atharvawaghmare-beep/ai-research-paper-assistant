"""Phase 21 section-detection benchmark: draft the gold contents for review.

For each document of the 'sections' benchmark (eval/corpus/manifest.json)
this writes candidate headings to eval/review/sections_review.csv for the
team to accept / edit / reject / add. The drafts deliberately do NOT come
from the app's own detector (paper_structure_service), so the gold is not
the system grading itself:

- if the PDF has a built-in outline (bookmarks), its level-1/2 entries;
- otherwise, every heading-like line: a line set noticeably larger than the
  page's body text or in bold, at most 14 words, not a page number or a line
  repeated on many pages (running header). This list is generous on purpose —
  reviewers reject what isn't a real heading.

Gold scope (stated in the review instructions): headings of the main text,
from the first heading (Abstract counts) up to, not including, References /
Bibliography / Appendix. Level 1 = section/chapter, level 2 = subsection.
Slide decks: a heading is the title of a slide where a new topic starts.

Each heading is located as (page, line), the line index in the page's plain
text (chunking_service.page_plain_text — the same text the app uses), so the
scorer can check boundaries to within one line.

Usage (from backend/):  python eval/sections/draft_gold.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
BACKEND = EVAL.parent
sys.path.insert(0, str(BACKEND))

import pymupdf  # noqa: E402

from app.services.chunking_service import page_plain_text  # noqa: E402

REVIEW = EVAL / "review" / "sections_review.csv"
PDFS = EVAL / "corpus" / "pdfs"
MAX_WORDS = 14
COLUMNS = ["doc", "page", "line", "level", "heading", "draft_source", "decision", "edited_heading", "edited_level", "reviewer", "notes"]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def locate(page_lines: list[str], title: str) -> int | None:
    """Line index of `title` on a page (the title may wrap over two lines)."""
    target = re.sub(r"[^a-z0-9]", "", title.lower())
    if not target:
        return None
    for i, line in enumerate(page_lines):
        joined = re.sub(r"[^a-z0-9]", "", (line + (page_lines[i + 1] if i + 1 < len(page_lines) else "")).lower())
        here = re.sub(r"[^a-z0-9]", "", line.lower())
        if here and (here == target or joined.startswith(target) or (len(here) >= 6 and target.startswith(here) and joined.startswith(target[: len(joined)]))):
            return i
    return None


def outline_candidates(doc: pymupdf.Document, texts: list[list[str]]) -> list[dict]:
    rows = []
    for level, title, page in doc.get_toc():
        if level > 2 or page < 1:
            continue
        line = locate(texts[page - 1], title)
        rows.append({"page": page, "line": "" if line is None else line, "level": level, "heading": normalize(title), "draft_source": "pdf_outline"})
    return rows


def font_candidates(doc: pymupdf.Document, texts: list[list[str]]) -> list[dict]:
    spans_by_page = []
    sizes = []
    for page in doc:
        lines = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = normalize("".join(span["text"] for span in line["spans"]))
                if not text:
                    continue
                size = max(span["size"] for span in line["spans"])
                bold = all(span["flags"] & 16 or "bold" in span["font"].lower() for span in line["spans"] if span["text"].strip())
                lines.append((text, size, bold))
                sizes.extend([span["size"]] * len(span["text"]) for span in line["spans"])
        spans_by_page.append(lines)
    flat = [s for group in sizes for s in group]
    body = median(flat) if flat else 10.0
    repeats = Counter(text for lines in spans_by_page for text, _, _ in lines)
    rows = []
    for page_number, lines in enumerate(spans_by_page, start=1):
        for text, size, bold in lines:
            words = text.split()
            if len(words) > MAX_WORDS or repeats[text] > 3 or re.fullmatch(r"[\d\s.,/|-]+", text):
                continue
            if size >= body * 1.12 or bold:
                line = locate(texts[page_number - 1], text)
                rows.append({"page": page_number, "line": "" if line is None else line, "level": "", "heading": text, "draft_source": "font_or_bold"})
    return rows


def main() -> int:
    manifest = json.loads((EVAL / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    if REVIEW.exists():
        print(f"{REVIEW} exists — it may hold review work; refusing to overwrite.", file=sys.stderr)
        return 1
    written = 0
    with REVIEW.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for entry in manifest["documents"]:
            if "sections" not in entry["benchmarks"]:
                continue
            doc = pymupdf.open(PDFS / f"{entry['key']}.pdf")
            texts = [page_plain_text(page).split("\n") for page in doc]
            rows = outline_candidates(doc, texts) if len(doc.get_toc()) >= 2 else []
            if not rows:
                rows = font_candidates(doc, texts)
            for row in rows:
                writer.writerow({"doc": entry["key"], **row})
                written += 1
            print(f"  {entry['key']:16s} {len(rows):4d} candidates ({rows[0]['draft_source'] if rows else 'none'})")
            doc.close()
    print(f"{written} candidate headings -> {REVIEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
