"""Phase 21 document corpus: fetch/verify the PDFs the benchmarks use.

The PDFs live in eval/corpus/pdfs/ (gitignored — third-party papers and the
team's own report are not committed); eval/corpus/manifest.json (committed)
records, for each document, where it comes from, its sha256, its layout, and
which benchmarks use it. arXiv documents are downloaded by id; "local"
documents must be copied in by hand (the manifest says from where).

Usage (from backend/):
    python eval/corpus/fetch_corpus.py            # download missing arXiv PDFs, verify every sha256
    python eval/corpus/fetch_corpus.py --record   # first time only: write the sha256s into the manifest
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
sys.path.insert(0, str(BACKEND))
PDFS = HERE / "pdfs"
MANIFEST = HERE / "manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    record = "--record" in sys.argv
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    PDFS.mkdir(parents=True, exist_ok=True)
    from app.config.settings import get_settings
    from app.services.external_paper_service import _http_client  # ALPN-safe client (see CLAUDE.md)

    problems = 0
    with _http_client(get_settings()) as client:
        for doc in manifest["documents"]:
            path = PDFS / f"{doc['key']}.pdf"
            if not path.exists() and doc["source"].startswith("arxiv:"):
                arxiv_id = doc["source"].split(":", 1)[1]
                response = client.get(f"https://arxiv.org/pdf/{arxiv_id}", follow_redirects=True, timeout=120)
                response.raise_for_status()
                if not response.content.startswith(b"%PDF-"):
                    print(f"  {doc['key']}: not a PDF from arXiv")
                    problems += 1
                    continue
                path.write_bytes(response.content)
                print(f"  downloaded {doc['key']} ({len(response.content) // 1024} KB)")
            if not path.exists():
                print(f"  MISSING {doc['key']}: copy it from {doc.get('origin', '?')} to {path}")
                problems += 1
                continue
            digest = sha256(path)
            if record and not doc.get("sha256"):
                doc["sha256"] = digest
            elif doc.get("sha256") != digest:
                print(f"  SHA MISMATCH {doc['key']}: expected {doc.get('sha256')}, got {digest}")
                problems += 1
    if record:
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(manifest['documents'])} documents, {problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
