"""Phase 21 answer benchmark: the reviewed questions asked through the real
chat endpoint (POST /papers/{id}/chat, fresh=true so the per-user answer
memory never answers for the system), one new session per question.

Metrics (bootstrap 95% CIs over questions):
- correctness (automatic): share of a question's gold key facts present in
  the answer (normalised); "all key facts" rate as the strict version;
- LLM-judge (Llama 3, rubric 0 wrong / 1 partly / 2 correct against the gold
  sentence) — a team member re-grades 30 random answers
  (eval/review/judge_spotcheck.csv) and the agreement is reported;
- citation precision: share of cited sentences whose cited passage supports
  them (best ~3-sentence window of the cited chunk vs the sentence, with the
  same cross-encoder, logit >= SUPPORT_THRESHOLD); citation recall: share of
  answerable questions where a cited passage contains a gold sentence;
- faithfulness: numbers in the answer's paper part that occur nowhere in the
  paper (assistant_service.unsupported_numbers) — must be 0;
- refusal precision / recall / F1 with not_in_paper as the positive class
  (a refusal = the answer says the paper doesn't cover it).
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
BACKEND = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(BACKEND))

from common.stats import bootstrap_ci, mean_ci  # noqa: E402
from retrieval.score import contains, load_questions, norm  # noqa: E402

PAPER_IDS = EVAL / "corpus" / "paper_ids.json"
SPOTCHECK = EVAL / "review" / "judge_spotcheck.csv"
EVAL_EMAIL = "eval-harness@example.com"
EVAL_PASSWORD = "eval-harness-password-not-a-real-account"
SUPPORT_THRESHOLD = 0.0
REFUSAL_RE = re.compile(
    r"\b(doesn't|does not|don't|do not) (mention|say|state|specify|report|describe|discuss|provide)|"
    r"\bnot (mentioned|stated|specified|reported|covered)\b|\bcouldn't find\b|\bno information\b|\bdon't know\b",
    re.I,
)
JUDGE_PROMPT = (
    "You grade answers of a research-paper assistant. Given the question, the GOLD evidence from the paper and "
    "the system's answer, reply with JSON only: {\"score\": 0, 1 or 2, \"reason\": \"one sentence\"} — 2 = the "
    "answer is correct and complete with respect to the gold evidence, 1 = partly correct or incomplete, 0 = wrong, "
    "missing, or claims the paper doesn't cover it."
)
_TAG_RE = re.compile(r"\[(S|P)(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(*])")


def judge(question: str, gold: str, answer: str) -> int | None:
    from app.services.llm_service import LLMGenerationError, generate_chat_completion

    try:
        data = json.loads(
            generate_chat_completion(
                [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": f"Question: {question}\nGOLD: {gold}\nAnswer: {answer}"}],
                json_mode=True,
                temperature=0.0,
            )
        )
        score = int(data.get("score"))
        return score if score in (0, 1, 2) else None
    except (LLMGenerationError, ValueError, TypeError):
        return None


def citation_support(answer: str, citations: list[dict], chunk_text: dict[int, str]) -> tuple[int, int]:
    """(supported, total) over answer sentences that carry a tag."""
    from app.services.retrieval_service import _sentence_windows, get_cross_encoder

    by_tag = {}
    for c in citations:
        key = ("P" if c.get("kind") == "summary" else "S") + str(c["marker"])
        by_tag[key] = chunk_text.get(c.get("chunk_id")) if c.get("chunk_id") else c.get("snippet", "")
    pairs, owners = [], []
    for si, sentence in enumerate(_SENTENCE_RE.split(answer)):
        tags = [f"{k}{n}" for k, n in _TAG_RE.findall(sentence)]
        text = _TAG_RE.sub("", sentence).strip()
        if not tags or len(text) < 15:
            continue
        for tag in tags:
            for window in _sentence_windows(by_tag.get(tag) or "") or [""]:
                pairs.append((text, window))
                owners.append(si)
    if not pairs:
        return 0, 0
    scores = get_cross_encoder().predict(pairs)
    best: dict[int, float] = {}
    for si, s in zip(owners, scores):
        best[si] = max(best.get(si, -1e9), float(s))
    return sum(v >= SUPPORT_THRESHOLD for v in best.values()), len(best)


def score(split: str, base_url: str = "http://127.0.0.1:8000/api/v1", with_judge: bool = True, questions_path: Path | None = None) -> dict:
    from sqlalchemy import select

    from app.config.database import SessionLocal
    from app.models.document_chunk import DocumentChunk
    from app.models.document_chunk_v2 import DocumentChunkV2
    from app.services.assistant_service import unsupported_numbers

    paper_ids = json.loads(PAPER_IDS.read_text(encoding="utf-8"))
    questions = load_questions(split, questions_path)
    client = httpx.Client(timeout=300)
    token = client.post(f"{base_url}/auth/login", json={"email": EVAL_EMAIL, "password": EVAL_PASSWORD}).json()["token"]["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    db = SessionLocal()
    paper_text: dict[int, str] = {}
    rows = []
    try:
        for q in questions:
            pid = paper_ids[q["doc"]]
            if pid not in paper_text:
                paper_text[pid] = "\n".join(db.scalars(select(DocumentChunk.content).where(DocumentChunk.paper_id == pid)))
            for _ in range(10):  # the chat endpoint allows 10 requests/minute
                turn = client.post(f"{base_url}/papers/{pid}/chat", headers=headers, json={"message": q["question"], "fresh": True})
                if turn.status_code != 429:
                    break
                time.sleep(15)
            turn.raise_for_status()
            message = turn.json()["assistant_message"]
            answer, citations = message["content"], message.get("citations") or []
            chunk_ids = [c["chunk_id"] for c in citations if c.get("chunk_id")]
            chunk_text = {c.id: c.content for c in db.scalars(select(DocumentChunk).where(DocumentChunk.id.in_(chunk_ids)))} if chunk_ids else {}
            if chunk_ids:  # Phase 26: v2 chunk ids live in their own table
                chunk_text.update({c.id: c.content for c in db.scalars(select(DocumentChunkV2).where(DocumentChunkV2.id.in_(chunk_ids)))})
            answerable = q["type"] != "not_in_paper"
            refused = bool(REFUSAL_RE.search(answer))
            facts = [f for f in q.get("key_facts", []) if f]
            fact_share = (sum(norm(f) in norm(answer) for f in facts) / len(facts)) if (answerable and facts) else None
            golds = [g for g in (q.get("gold_sentence"), q.get("gold_sentence_2")) if g]
            cited_gold = any(contains(chunk_text.get(c.get("chunk_id"), "") or c.get("snippet", ""), g) for c in citations for g in golds) if answerable else None
            supported, cited_sentences = citation_support(answer, citations, chunk_text)
            row = {
                "qid": q["qid"],
                "type": q["type"],
                "answerable": answerable,
                "refused": refused,
                "key_fact_share": fact_share,
                "all_key_facts": (fact_share == 1.0) if fact_share is not None else None,
                "cited_gold": cited_gold,
                "supported_citations": supported,
                "cited_sentences": cited_sentences,
                "unsupported_numbers": len(unsupported_numbers(answer, paper_text[pid], q["question"])),
                "judge": judge(q["question"], " ".join(golds), answer) if (with_judge and answerable) else None,
                "answer": answer,
            }
            rows.append(row)
            print(f"  {q['qid']:22s} facts={fact_share} refused={refused} judge={row['judge']}", flush=True)
    finally:
        db.close()

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def refusal_prf(idx):
        sample = [rows[i] for i in idx]
        tp = sum(r["refused"] and not r["answerable"] for r in sample)
        fp = sum(r["refused"] and r["answerable"] for r in sample)
        fn = sum(not r["refused"] and not r["answerable"] for r in sample)
        p = tp / (tp + fp) if tp + fp else 0.0
        rcl = tp / (tp + fn) if tp + fn else 0.0
        return p, rcl, (2 * p * rcl / (p + rcl) if p + rcl else 0.0)

    import numpy as np

    refusal = {}
    for k, name in enumerate(("precision", "recall", "f1")):
        value = refusal_prf(np.arange(len(rows)))[k]
        lo, hi = bootstrap_ci(len(rows), lambda idx, k=k: refusal_prf(idx)[k])
        refusal[name] = {"value": value, "ci95": [lo, hi], "n": len(rows)}
    supported = sum(r["supported_citations"] for r in rows)
    cited = sum(r["cited_sentences"] for r in rows)
    result = {
        "benchmark": "answer",
        "split": split,
        "questions": len(rows),
        "answerable": len(answerable),
        "not_in_paper": len(unanswerable),
        "key_fact_share": mean_ci([r["key_fact_share"] for r in answerable if r["key_fact_share"] is not None]),
        "all_key_facts": mean_ci([float(r["all_key_facts"]) for r in answerable if r["all_key_facts"] is not None]),
        "judge_score_0_2": mean_ci([r["judge"] for r in answerable if r["judge"] is not None]),
        "citation_precision": mean_ci([r["supported_citations"] / r["cited_sentences"] for r in rows if r["cited_sentences"]]),
        "citation_precision_pooled": {"value": supported / cited if cited else None, "n": cited},
        "citation_recall": mean_ci([float(r["cited_gold"]) for r in answerable]),
        "faithfulness_unsupported_numbers": {"value": sum(r["unsupported_numbers"] for r in rows), "answers_with_any": sum(r["unsupported_numbers"] > 0 for r in rows)},
        "refusal": refusal,
        "per_question": rows,
    }
    if with_judge and questions_path is None:
        write_spotcheck(rows, questions, split)
    return result


def write_spotcheck(rows: list[dict], questions: list[dict], split: str) -> None:
    """30 random judged answers for a human to re-grade (judge agreement)."""
    by_id = {q["qid"]: q for q in questions}
    judged = [r for r in rows if r["judge"] is not None]
    sample = random.Random(21).sample(judged, min(30, len(judged)))
    path = SPOTCHECK.with_name(f"judge_spotcheck_{split}.csv")
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["qid", "question", "gold_evidence", "answer", "llm_judge_score", "human_score_0_1_2", "reviewer"])
        for r in sample:
            q = by_id[r["qid"]]
            writer.writerow([r["qid"], q["question"], " ".join(g for g in (q.get("gold_sentence"), q.get("gold_sentence_2")) if g), r["answer"], r["judge"], "", ""])


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    out = score(split)
    print(json.dumps({k: v for k, v in out.items() if k != "per_question"}, indent=1))
