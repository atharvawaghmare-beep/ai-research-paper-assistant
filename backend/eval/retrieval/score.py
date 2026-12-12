"""Phase 21 retrieval benchmark: score retrieval against the reviewed gold
evidence (eval/retrieval/data/questions.jsonl, built from the team's review).

Systems:
- "chat" (the baseline — what chat uses today): the assistant's own query
  construction (understand() + did_you_mean on its first query and on the
  question) then retrieve_for_chat() top 8; a "section" question gets that
  section's passages first, as answer_chat() does. Built from the same public
  functions answer_chat() calls (assistant_service is not changed).
- "retrieve_chunks_top5": the pre-Phase-23 retrieval (retrieve_chunks with its
  defaults), for reference.

A returned chunk "contains" a gold sentence when, after normalisation
(lowercase, ligatures, whitespace and line-break hyphens removed), the gold
sentence is a substring of the chunk or their longest common block covers at
least half of the gold sentence (a sentence split across two chunks counts for
the chunk holding most of it).

Metrics (answerable questions; not_in_paper questions have no gold evidence):
Recall@1/3/5/8 (share of a question's gold sentences inside the top k),
MRR (first hit), nDCG@8 (binary relevance), section accuracy@1 (the top chunk
starts inside the gold section), each overall and per question type, with
bootstrap 95% CIs over questions.
"""

from __future__ import annotations

import difflib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
BACKEND = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(BACKEND))

from common.stats import mean_ci  # noqa: E402

QUESTIONS = HERE / "data" / "questions.jsonl"
PAPER_IDS = EVAL / "corpus" / "paper_ids.json"
KS = (1, 3, 5, 8)


# Which gold's normalization the scorers use: "v1" (the rule below, the frozen
# v1 gold was checked with it) or "v2" (gold_v2/validate_v2.py's rule, which the
# v2 gold was checked with). run_all.py --gold v2 sets "v2"; default unchanged.
GOLD_NORMALIZATION = "v1"


def norm(text: str) -> str:
    if GOLD_NORMALIZATION == "v2":
        from gold_v2.validate_v2 import norm as norm_v2

        return norm_v2(text)
    # One rule everywhere (gold sentences, paper text, chunks): a hyphen followed
    # by whitespace is a line-break hyphen ("lay-\ners", or "lay- ers" once
    # lines are joined) and is dropped with the whitespace.
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("−", "-")
    text = re.sub(r"-\s+", "", text)
    return re.sub(r"\s+", "", text).lower()


def contains(chunk: str, gold: str) -> bool:
    c, g = norm(chunk), norm(gold)
    if not g:
        return False
    if g in c:
        return True
    block = difflib.SequenceMatcher(None, c, g, autojunk=False).find_longest_match(0, len(c), 0, len(g))
    return block.size >= 0.5 * len(g)


def load_questions(split: str, path: Path | None = None) -> list[dict]:
    """The frozen questions of a split (`path` only for smoke tests on scratch data)."""
    rows = [json.loads(line) for line in (path or QUESTIONS).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if r["split"] == split]


def chat_retrieval(db, paper, question: str) -> list:
    """The passages chat's answer step would see for a fresh, single question."""
    from app.services import assistant_service as a
    from app.services.retrieval_service import retrieve_for_chat

    plan = a.understand([paper], question, [])
    vocabulary = a._paper_vocabulary(db, [paper.id])
    corrected = [a.did_you_mean(q, vocabulary) for q in (plan.queries[:1] or [question])]
    queries = list(dict.fromkeys([*corrected, a.did_you_mean(question, vocabulary)]))[: a.MAX_QUERIES]
    extra = []
    if plan.intent == "section":
        section = a._find_section(a._outline(paper), plan.section_ref, question)
        if section is not None:
            extra = a._section_passages(db, paper, section)
            queries = [f'{section["heading"]} {plan.queries[0] if plan.queries else ""}'.strip()]
    if plan.intent == "equation" and plan.equation_ref is not None:
        _, extracted = a._equation_items(paper, plan.equation_ref)
        queries = list(dict.fromkeys([f"equation ({plan.equation_ref}) {extracted or ''}".strip(), question]))[: a.MAX_QUERIES]
    # Mirrors answer_chat: with CHAT_SEARCH_QUESTION_SCORING (default) the
    # passages are ranked against the user's own (spelling-matched) question.
    from app.config.settings import get_settings

    score_query = a.did_you_mean(question, vocabulary) if get_settings().chat_search_question_scoring else None
    passages = retrieve_for_chat(db, [paper.id], queries, top_k=6 if extra else 8, score_query=score_query)
    seen = {p.chunk_id for p in extra}
    return (extra + [p for p in passages if p.chunk_id not in seen])[:10]


def legacy_retrieval(db, paper, question: str) -> list:
    from app.services.retrieval_service import retrieve_chunks

    return retrieve_chunks(db, [paper.id], question)


def score(split: str, system: str = "chat", questions_path: Path | None = None) -> dict:
    from sqlalchemy import select

    from app.config.database import SessionLocal
    from app.config.settings import get_settings
    from app.models.document_chunk import DocumentChunk
    from app.models.document_chunk_v2 import V2_CHUNK_ID_START, DocumentChunkV2
    from app.models.uploaded_paper import UploadedPaper
    from app.services.paper_structure_service import extract_structure_with_text

    retrieve = {"chat": chat_retrieval, "retrieve_chunks_top5": legacy_retrieval}[system]
    paper_ids = json.loads(PAPER_IDS.read_text(encoding="utf-8"))
    questions = [q for q in load_questions(split, questions_path) if q["type"] != "not_in_paper"]
    db = SessionLocal()
    structures: dict[str, object] = {}
    per_question = []
    try:
        for q in questions:
            paper = db.get(UploadedPaper, paper_ids[q["doc"]])
            if q["doc"] not in structures:
                structures[q["doc"]] = extract_structure_with_text(Path(paper.storage_path))[0]
            structure = structures[q["doc"]]
            passages = retrieve(db, paper, q["question"])
            golds = [g for g in (q["gold_sentence"], q.get("gold_sentence_2")) if g]
            relevant = [[contains(p.content, g) for g in golds] for p in passages]
            hits = [any(r) for r in relevant]
            recall = {}
            for k in KS:
                found = {gi for row in relevant[:k] for gi, ok in enumerate(row) if ok}
                recall[k] = len(found) / len(golds)
            first = next((i for i, h in enumerate(hits) if h), None)
            dcg = sum(1 / math.log2(i + 2) for i, h in enumerate(hits[:8]) if h)
            ideal = sum(1 / math.log2(i + 2) for i in range(min(len(golds), 8)))
            section = structure.sections[q["gold_section_index"]] if q.get("gold_section_index") is not None else None
            top_start = None
            if passages:
                # v2 chunk ids (Phase 26) start at V2_CHUNK_ID_START; both tables
                # share the full-text offsets the gold sections use.
                table = DocumentChunkV2 if passages[0].chunk_id >= V2_CHUNK_ID_START else DocumentChunk
                chunk = db.scalar(select(table).where(table.id == passages[0].chunk_id))
                top_start = chunk.character_start if chunk else None
            section_ok = (
                section is not None and top_start is not None and section.char_start <= top_start < section.char_end
            )
            per_question.append(
                {
                    "qid": q["qid"],
                    "type": q["type"],
                    **{f"recall@{k}": recall[k] for k in KS},
                    "rr": 1 / (first + 1) if first is not None else 0.0,
                    "ndcg@8": dcg / ideal if ideal else 0.0,
                    "section_acc@1": float(section_ok) if section is not None else None,
                    "returned": len(passages),
                }
            )
            print(f"  {q['qid']:22s} R@5={recall[5]:.2f} rr={per_question[-1]['rr']:.2f}", flush=True)
    finally:
        db.close()

    def summarize(rows: list[dict]) -> dict:
        out = {f"recall@{k}": mean_ci([r[f"recall@{k}"] for r in rows]) for k in KS}
        out["mrr"] = mean_ci([r["rr"] for r in rows])
        out["ndcg@8"] = mean_ci([r["ndcg@8"] for r in rows])
        out["section_accuracy@1"] = mean_ci([r["section_acc@1"] for r in rows if r["section_acc@1"] is not None])
        return out

    types = sorted({r["type"] for r in per_question})
    return {
        "benchmark": "retrieval",
        "system": system,
        "retrieval_index_version": get_settings().retrieval_index_version,
        "split": split,
        "questions": len(per_question),
        **summarize(per_question),
        "by_type": {t: {"n": sum(r["type"] == t for r in per_question), **summarize([r for r in per_question if r["type"] == t])} for t in types},
        "per_question": per_question,
    }


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    system = sys.argv[2] if len(sys.argv) > 2 else "chat"
    out = score(split, system)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_question", "by_type")}, indent=1))
