"""Phase 21: make sure every 'retrieval' document is in the eval account
(eval-harness@example.com), uploaded through the normal API so it goes
through the real ingestion pipeline, and record its paper id.

Writes eval/corpus/paper_ids.json ({doc key: paper id}) — machine-specific
(ids depend on the local database), so it is gitignored.

Usage (from backend/, backend running):
    python eval/corpus/upload_retrieval_corpus.py [--base-url http://127.0.0.1:8000/api/v1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
EVAL_EMAIL = "eval-harness@example.com"
EVAL_PASSWORD = "eval-harness-password-not-a-real-account"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/api/v1")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    client = httpx.Client(timeout=300)
    token = client.post(f"{base}/auth/login", json={"email": EVAL_EMAIL, "password": EVAL_PASSWORD}).json()["token"]["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    library = client.get(f"{base}/papers/", headers=headers).json()
    by_checksum = {p.get("checksum_sha256"): p for p in library}
    ids: dict[str, int] = {}
    for doc in manifest["documents"]:
        if "retrieval" not in doc["benchmarks"]:
            continue
        path = HERE / "pdfs" / f"{doc['key']}.pdf"
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        paper = by_checksum.get(checksum)
        if paper is None:
            with path.open("rb") as fh:
                response = client.post(
                    f"{base}/papers/upload", headers=headers, files={"file": (f"{doc['key']}.pdf", fh, "application/pdf")}
                )
            response.raise_for_status()
            paper = response.json()
            print(f"  uploaded {doc['key']} -> paper {paper['id']}")
        while paper["processing_status"] not in ("ready", "failed"):
            time.sleep(3)
            paper = client.get(f"{base}/papers/{paper['id']}", headers=headers).json()
        print(f"  {doc['key']:14s} paper {paper['id']:4d} {paper['processing_status']}")
        ids[doc["key"]] = paper["id"]
    (HERE / "paper_ids.json").write_text(json.dumps(ids, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
