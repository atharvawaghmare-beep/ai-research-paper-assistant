"""
Print the table of contents paper_structure_service detects for one or more
PDFs: each section's kind (front matter / body / back matter), pages and
subsections, how much text it holds, and a check that section offsets use the
same coordinates as the chunker's offsets.

Usage:
    python inspect_paper_structure.py path/to/paper.pdf [more.pdf ...]
"""

import sys
from pathlib import Path

backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

from app.services.chunking_service import chunk_paper_text
from app.services.paper_structure_service import extract_structure_with_text, section_text

_KIND_LABELS = {"front_matter": " (front matter)", "back_matter": " (back matter)", "section": ""}


def inspect(pdf_path: Path) -> None:
    structure, full_text = extract_structure_with_text(pdf_path)
    print("=" * 78)
    print(f"{pdf_path.name}")
    print(f"strategy: {structure.strategy} | pages: {structure.page_count} | sections: {len(structure.sections)}")
    print("-" * 78)
    for index, section in enumerate(structure.sections):
        pages = f"p.{section.page_start}" if section.page_start == section.page_end else f"pp.{section.page_start}-{section.page_end}"
        print(f"{index + 1:2d}. {section.title[:58]:58s} {pages:>9s}{_KIND_LABELS[section.kind]}")
        for subsection in section.subsections[:6]:
            print(f"      - {subsection[:66]}")
        if len(section.subsections) > 6:
            print(f"      - ... {len(section.subsections) - 6} more")

    lengths = [len(section_text(full_text, section)) for section in structure.sections]
    total = max(len(full_text.strip()), 1)
    main = sum(length for section, length in zip(structure.sections, lengths) if section.kind != "back_matter")
    back = sum(length for section, length in zip(structure.sections, lengths) if section.kind == "back_matter")
    print("-" * 78)
    print(f"section text (chars): {lengths}")
    print(f"main text (summarized): {main:,} chars ({main / total:.0%}) | back matter: {back:,} chars ({back / total:.0%})")
    empty = [s.title for s, length in zip(structure.sections, lengths) if length < 40]
    if empty:
        print(f"sections with (almost) no extractable text: {empty}")

    # Offsets must match the chunker's coordinate space, or the summary would
    # read the wrong text: every chunk's content must sit at its recorded offset.
    chunks, _ = chunk_paper_text(pdf_path, paper_id=0)
    mismatched = [c.chunk_index for c in chunks if full_text[c.character_start : c.character_end] != c.content]
    print(f"chunk offsets consistent with section offsets: {'yes' if not mismatched else f'NO {mismatched[:5]}'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for argument in sys.argv[1:]:
        inspect(Path(argument))
