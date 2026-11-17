"""Validate a gold-v2 CSV (source.csv, or repaired.csv before it is frozen)
against the benchmark PDFs. Read-only: it never edits the CSV.

    python eval/gold_v2/validate_v2.py [CSV] [--report REPORT.csv]

Default: gold_v2/source.csv -> gold_v2/validation_report.csv. One report line per
row that has at least one problem (row = 1-based data row, header excluded).

Checks (answerable rows):
  not_in_pdf         a gold sentence does not occur in eval/corpus/pdfs/<paper>.pdf
  too_long           a gold sentence is longer than 400 characters (a page dump, not a sentence)
  key_fact_missing   a key fact (key_facts split on " | ") occurs in none of the row's gold sentences
  wrong_page         a gold sentence occurs in the PDF, but not on its stated page ±1
  missing_gold       answerable row without gold_sentence (or without a page for it)
  no_key_facts       answerable row without key facts
not_in_paper rows:
  not_in_paper_has_gold   answer / key_facts / page / section / gold columns must all be empty
Structural:
  unknown_paper, bad_page (page not an integer)

Normalization used for every comparison (both sides): Unicode NFKC (ligatures
ﬁ/ﬂ/ﬀ/ﬃ, sub/superscripts ₂ ² -> 2, compatibility forms), lowercase, all
hyphen/dash-like characters removed (so a line-break hyphen "Auto- Encoder" ==
"AutoEncoder" == "Auto-Encoder"), all whitespace removed.
"""

from __future__ import annotations

import argparse
import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
PDFS = EVAL / "corpus" / "pdfs"
MAX_SENTENCE_CHARS = 400
PAGE_TOLERANCE = 1
GOLD_FIELDS = ("answer", "key_facts", "page", "section", "gold_sentence", "page_2", "gold_sentence_2")
# hyphen-minus, soft hyphen, hyphen, non-breaking hyphen, figure dash, en dash, em dash, minus sign
_DASHES = set("-­‐‑‒–—−")


def normalize_with_offsets(text: str) -> tuple[str, list[int]]:
    """Normalized text and, for every normalized character, the offset of the
    source character it came from (used to place a gold sentence in the text)."""
    chars: list[str] = []
    offsets: list[int] = []
    for i, ch in enumerate(text):
        for out in unicodedata.normalize("NFKC", ch).lower():
            if out.isspace() or out in _DASHES:
                continue
            chars.append(out)
            offsets.append(i)
    return "".join(chars), offsets


def norm(text: str) -> str:
    return normalize_with_offsets(text or "")[0]


def split_facts(key_facts: str) -> list[str]:
    return [f.strip() for f in (key_facts or "").split(" | ") if f.strip()]


class PaperText:
    """Per-page text of one PDF (the same per-page text the app chunks)."""

    def __init__(self, pdf: Path):
        import pymupdf

        with pymupdf.open(pdf) as doc:
            self.pages = [page.get_text("text").replace("\x00", "").strip() for page in doc]
        self.page_norm = [norm(p) for p in self.pages]
        self.full_norm = "".join(self.page_norm)

    def occurs(self, sentence: str) -> bool:
        return norm(sentence) in self.full_norm

    def on_page(self, sentence: str, page: int) -> bool:
        lo, hi = max(1, page - PAGE_TOLERANCE), min(len(self.pages), page + PAGE_TOLERANCE)
        window = "".join(self.page_norm[lo - 1 : hi])  # joined, so a sentence crossing a page break still counts
        return lo <= hi and norm(sentence) in window

    def found_on(self, sentence: str) -> list[int]:
        target = norm(sentence)
        hits = [i + 1 for i, text in enumerate(self.page_norm) if target in text]
        if not hits:
            hits = [i + 1 for i in range(len(self.page_norm) - 1) if target in self.page_norm[i] + self.page_norm[i + 1]]
        return hits


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def validate(path: Path) -> list[dict]:
    """One dict per problem row: row, paper, split, type, question, problems, details."""
    papers: dict[str, PaperText | None] = {}
    out = []
    for n, row in enumerate(read_rows(path), start=1):
        problems: list[tuple[str, str]] = []
        paper = (row.get("paper") or "").strip()
        if paper not in papers:
            pdf = PDFS / f"{paper}.pdf"
            papers[paper] = PaperText(pdf) if paper and pdf.exists() else None
        text = papers[paper]
        if (row.get("type") or "").strip() == "not_in_paper":
            filled = [f for f in GOLD_FIELDS if (row.get(f) or "").strip()]
            if filled:
                problems.append(("not_in_paper_has_gold", "non-empty: " + ", ".join(filled)))
        elif text is None:
            problems.append(("unknown_paper", f"no PDF eval/corpus/pdfs/{paper}.pdf"))
        else:
            sentences = []
            for sent_field, page_field in (("gold_sentence", "page"), ("gold_sentence_2", "page_2")):
                sentence = (row.get(sent_field) or "").strip()
                page_raw = (row.get(page_field) or "").strip()
                if not sentence:
                    if sent_field == "gold_sentence":
                        problems.append(("missing_gold", "gold_sentence is empty"))
                    continue
                sentences.append(sentence)
                if len(sentence) > MAX_SENTENCE_CHARS:
                    problems.append(("too_long", f"{sent_field} has {len(sentence)} chars (> {MAX_SENTENCE_CHARS})"))
                if not text.occurs(sentence):
                    problems.append(("not_in_pdf", f"{sent_field} not found in {paper}.pdf: {sentence[:90]!r}"))
                    continue
                if not page_raw:
                    problems.append(("missing_gold", f"{page_field} is empty"))
                elif not page_raw.isdigit():
                    problems.append(("bad_page", f"{page_field}={page_raw!r} is not an integer"))
                elif not text.on_page(sentence, int(page_raw)):
                    problems.append(("wrong_page", f"{sent_field} stated p.{page_raw}, found on p.{text.found_on(sentence)}"))
            facts = split_facts(row.get("key_facts", ""))
            if not facts:
                problems.append(("no_key_facts", "key_facts is empty"))
            joined = [norm(s) for s in sentences]
            missing = [f for f in facts if not any(norm(f) in s for s in joined)]
            if missing and sentences:
                problems.append(("key_fact_missing", "not in the gold sentence(s): " + " | ".join(missing)))
        if problems:
            out.append(
                {
                    "row": n,
                    "paper": paper,
                    "split": row.get("split", ""),
                    "type": row.get("type", ""),
                    "question": (row.get("question") or "")[:160],
                    "problems": ";".join(sorted({code for code, _ in problems})),
                    "details": " || ".join(detail for _, detail in problems),
                }
            )
    return out


def write_report(problems: list[dict], report: Path) -> None:
    with report.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["row", "paper", "split", "type", "question", "problems", "details"])
        writer.writeheader()
        writer.writerows(problems)


def counts(problems: list[dict]) -> Counter:
    return Counter(code for p in problems for code in p["problems"].split(";"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path, default=HERE / "source.csv")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    report = args.report or (HERE / "validation_report.csv" if args.csv.name == "source.csv" else args.csv.with_name(args.csv.stem + "_validation_report.csv"))
    rows = read_rows(args.csv)
    problems = validate(args.csv)
    write_report(problems, report)
    answerable = sum((r.get("type") or "").strip() != "not_in_paper" for r in rows)
    print(f"{args.csv.name}: {len(rows)} rows ({answerable} answerable); {len(problems)} rows with problems -> {report.name}")
    for code, n in sorted(counts(problems).items(), key=lambda x: -x[1]):
        print(f"  {code:24s} {n}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
