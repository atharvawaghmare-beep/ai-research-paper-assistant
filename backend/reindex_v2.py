"""Phase 26: build the v2 retrieval index for papers (resumable).

    python reindex_v2.py --paper-ids 52 53 ...   [--embedder NAME] [--no-headers] [--rechunk] [--force]
    python reindex_v2.py --all                   (every ready paper)

Skips papers whose job for this index (chunker v2 + embedder + header setting)
is already "ready" unless --force / --rechunk. Prints one line per paper with
the chunk count and time. v1 chunks and the v1 FAISS index are never touched.
"""

from __future__ import annotations

import argparse
import sys

from sqlalchemy import select

sys.path.insert(0, ".")

from app.config.database import SessionLocal  # noqa: E402
from app.models.document_chunk_v2 import RetrievalIndexV2Job  # noqa: E402
from app.models.uploaded_paper import UploadedPaper  # noqa: E402
from app.services import index_v2_service, reindex_v2_service  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-ids", type=int, nargs="*", default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--embedder", default=None)
    parser.add_argument("--no-headers", action="store_true")
    parser.add_argument("--rechunk", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    key = index_v2_service.index_key(args.embedder, False if args.no_headers else None)
    db = SessionLocal()
    try:
        if args.all:
            ids = list(db.scalars(select(UploadedPaper.id).where(UploadedPaper.processing_status == "ready").order_by(UploadedPaper.id)))
        else:
            ids = args.paper_ids
        print(f"index {key}: {len(ids)} paper(s)", flush=True)
        failed = 0
        for pid in ids:
            paper = db.get(UploadedPaper, pid)
            if paper is None:
                print(f"  paper {pid}: not found")
                failed += 1
                continue
            done = db.scalar(select(RetrievalIndexV2Job).where(RetrievalIndexV2Job.paper_id == pid, RetrievalIndexV2Job.index_key == key))
            if done is not None and done.status == "ready" and not (args.force or args.rechunk):
                print(f"  paper {pid}: already ready ({done.chunk_count} chunks)")
                continue
            job = reindex_v2_service.build_paper_v2(db, paper, key, force_rechunk=args.rechunk)
            failed += job.status != "ready"
            print(f"  paper {pid}: {job.status} — {job.chunk_count} chunks in {job.seconds}s {job.error or ''}", flush=True)
        return 1 if failed else 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
