"""Phase 26 ablations on the DEV split only (never test).

    python eval/retrieval/ablate_v2.py plan            # cache chat's query plan per dev question (LLM, once)
    python eval/retrieval/ablate_v2.py run <label>     # score retrieval with the current settings / env

`plan` stores, for every answerable dev question, the queries chat's
understanding step produces and the ids of any section passages it adds (as
retrieval/score.py's chat_retrieval does), so every variant is scored on the
same queries and differences come from retrieval alone. `run` then calls
retrieve_for_chat() — which serves v1 or v2 according to
RETRIEVAL_INDEX_VERSION and the RETRIEVAL_V2_* settings — and appends a line
to retrieval/cache/ablations_dev.jsonl. The official numbers come from
eval/run_all.py (full pipeline), not from this script.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(EVAL.parent))

from common.stats import mean_ci  # noqa: E402
from retrieval.score import KS, PAPER_IDS, contains, load_questions  # noqa: E402

CACHE = HERE / "cache"
PLANS = CACHE / "plans_dev.json"


def plan() -> None:
    from app.config.database import SessionLocal
    from app.models.uploaded_paper import UploadedPaper
    from app.services import assistant_service as a

    paper_ids = json.loads(PAPER_IDS.read_text(encoding="utf-8"))
    out = {}
    db = SessionLocal()
    try:
        for q in [q for q in load_questions("dev") if q["type"] != "not_in_paper"]:
            paper = db.get(UploadedPaper, paper_ids[q["doc"]])
            p = a.understand([paper], q["question"], [])
            vocabulary = a._paper_vocabulary(db, [paper.id])
            corrected = [a.did_you_mean(x, vocabulary) for x in (p.queries[:1] or [q["question"]])]
            queries = list(dict.fromkeys([*corrected, a.did_you_mean(q["question"], vocabulary)]))[: a.MAX_QUERIES]
            extra = []
            if p.intent == "section":
                section = a._find_section(a._outline(paper), p.section_ref, q["question"])
                if section is not None:
                    extra = [c.chunk_id for c in a._section_passages(db, paper, section)]
                    queries = [f'{section["heading"]} {p.queries[0] if p.queries else ""}'.strip()]
            if p.intent == "equation" and p.equation_ref is not None:
                _, extracted = a._equation_items(paper, p.equation_ref)
                queries = list(dict.fromkeys([f"equation ({p.equation_ref}) {extracted or ''}".strip(), q["question"]]))[: a.MAX_QUERIES]
            out[q["qid"]] = {"queries": queries, "extra": extra}
            print(q["qid"], queries, flush=True)
    finally:
        db.close()
    CACHE.mkdir(exist_ok=True)
    PLANS.write_text(json.dumps(out, indent=1), encoding="utf-8")


def run(label: str) -> dict:
    from sqlalchemy import select

    from app.config.database import SessionLocal
    from app.config.settings import get_settings
    from app.models.document_chunk import DocumentChunk
    from app.models.document_chunk_v2 import V2_CHUNK_ID_START, DocumentChunkV2
    from app.models.uploaded_paper import UploadedPaper
    from app.services.paper_structure_service import extract_structure_with_text
    from app.services.retrieval_service import RetrievedChunk, retrieve_for_chat

    plans = json.loads(PLANS.read_text(encoding="utf-8"))
    paper_ids = json.loads(PAPER_IDS.read_text(encoding="utf-8"))
    db = SessionLocal()
    rows, structures = [], {}
    started = time.perf_counter()
    try:
        for q in [q for q in load_questions("dev") if q["type"] != "not_in_paper"]:
            paper = db.get(UploadedPaper, paper_ids[q["doc"]])
            if q["doc"] not in structures:
                structures[q["doc"]] = extract_structure_with_text(Path(paper.storage_path))[0]
            p = plans[q["qid"]]
            extra = []
            for cid in p["extra"]:
                c = db.get(DocumentChunk, cid)
                extra.append(RetrievedChunk(c.id, c.paper_id, paper.title, c.chunk_index, c.content, c.page_start, c.page_end, 0, 0, 0, 0))
            passages = retrieve_for_chat(db, [paper.id], p["queries"], top_k=6 if extra else 8)
            seen = {x.chunk_id for x in extra}
            passages = (extra + [x for x in passages if x.chunk_id not in seen])[:10]
            golds = [g for g in (q["gold_sentence"], q.get("gold_sentence_2")) if g]
            relevant = [[contains(x.content, g) for g in golds] for x in passages]
            hits = [any(r) for r in relevant]
            recall = {k: len({gi for row in relevant[:k] for gi, ok in enumerate(row) if ok}) / len(golds) for k in KS}
            first = next((i for i, h in enumerate(hits) if h), None)
            section = structures[q["doc"]].sections[q["gold_section_index"]] if q.get("gold_section_index") is not None else None
            ok = None
            if section is not None:
                start = None
                if passages:
                    table = DocumentChunkV2 if passages[0].chunk_id >= V2_CHUNK_ID_START else DocumentChunk
                    chunk = db.scalar(select(table).where(table.id == passages[0].chunk_id))
                    start = chunk.character_start if chunk else None
                ok = float(start is not None and section.char_start <= start < section.char_end)
            dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hits[:8]) if h)
            ideal = sum(1 / math.log2(i + 2) for i in range(min(len(golds), 8)))
            rows.append({"qid": q["qid"], "type": q["type"], **{f"r{k}": recall[k] for k in KS}, "rr": 1 / (first + 1) if first is not None else 0.0, "ndcg": dcg / ideal, "sec": ok})
    finally:
        db.close()
    s = get_settings()
    result = {
        "label": label,
        "settings": {k: getattr(s, k) for k in ("retrieval_index_version", "retrieval_v2_embedder", "retrieval_v2_context_headers", "retrieval_v2_sci_bm25", "retrieval_v2_section_routing", "retrieval_v2_caption_routing")},
        "questions": len(rows),
        **{f"recall@{k}": mean_ci([r[f"r{k}"] for r in rows]) for k in KS},
        "mrr": mean_ci([r["rr"] for r in rows]),
        "ndcg@8": mean_ci([r["ndcg"] for r in rows]),
        "section_accuracy@1": mean_ci([r["sec"] for r in rows if r["sec"] is not None]),
        "seconds_per_question": round((time.perf_counter() - started) / max(1, len(rows)), 2),
        "by_type_mrr": {t: round(sum(r["rr"] for r in rows if r["type"] == t) / sum(r["type"] == t for r in rows), 3) for t in sorted({r["type"] for r in rows})},
        "per_question": rows,
    }
    with (CACHE / "ablations_dev.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result) + "\n")
    short = lambda m: f"{m['value']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"  # noqa: E731
    print(f"{label}: R@1 {short(result['recall@1'])} R@5 {short(result['recall@5'])} MRR {short(result['mrr'])} sec@1 {short(result['section_accuracy@1'])} ({result['seconds_per_question']} s/q)")
    print("  MRR by type:", result["by_type_mrr"])
    return result


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    else:
        run(sys.argv[2] if len(sys.argv) > 2 else "run")
