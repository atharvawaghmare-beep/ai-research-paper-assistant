"""Chat search ablations on the DEV split only (never test) — 2026-11-26.

    python eval/retrieval/ablate_chat_search.py scores    # cross-encoder scores per dev question (once, cached)
    python eval/retrieval/ablate_chat_search.py variants  # score every ranking variant from the cache

Why: on test, chat's retrieval (understand -> RRF over the rewritten query and
the question -> sentence-window re-ranking) had MRR 0.494, below plain
retrieve_chunks top 5 (0.652); on dev 0.610 vs 0.657. One visible cause: the
windows are scored against queries[0] — the model's rewrite — which can be off
topic (dev adam-02: "What is the dimension of the image vectors?" -> "adam
algorithm"). Each variant below changes one part of the ranking; all use the
same cached query plans (retrieval/cache/plans_dev.json), so differences come
from ranking alone. "current" re-implements retrieve_for_chat and is checked
against it question by question.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(EVAL.parent))

from common.stats import mean_ci  # noqa: E402
from retrieval.score import KS, PAPER_IDS, contains, load_questions  # noqa: E402

CACHE = HERE / "cache"
PLANS = CACHE / "plans_dev.json"
SCORES = CACHE / "chat_search_scores_dev.pkl"
RRF_K, PER_QUERY, POOL = 60, 12, 14


def build_scores() -> None:
    from app.config.database import SessionLocal
    from app.models.document_chunk import DocumentChunk
    from app.models.uploaded_paper import UploadedPaper
    from app.services import assistant_service as a
    from app.services.retrieval_service import _sentence_windows, get_cross_encoder, retrieve_chunks, retrieve_for_chat

    plans = json.loads(PLANS.read_text(encoding="utf-8"))
    paper_ids = json.loads(PAPER_IDS.read_text(encoding="utf-8"))
    ce = get_cross_encoder()
    db = SessionLocal()
    out = {}
    try:
        for q in [q for q in load_questions("dev") if q["type"] != "not_in_paper"]:
            paper = db.get(UploadedPaper, paper_ids[q["doc"]])
            plan = plans[q["qid"]]
            question = a.did_you_mean(q["question"], a._paper_vocabulary(db, [paper.id]))
            queries = plan["queries"]
            rankings = {query: retrieve_chunks(db, [paper.id], query, top_k=PER_QUERY) for query in dict.fromkeys([*queries, question, q["question"]])}
            legacy = {query: [c.chunk_id for c in retrieve_chunks(db, [paper.id], query, top_k=8)] for query in (question, q["question"])}
            pool = {}
            for ranked in rankings.values():
                for chunk in ranked:
                    pool.setdefault(chunk.chunk_id, chunk)
            score_queries = list(dict.fromkeys([queries[0], question]))
            windows = {cid: (_sentence_windows(c.content) or [c.content]) for cid, c in pool.items()}
            pairs, owners = [], []
            for cid, wins in windows.items():
                for wi, w in enumerate(wins):
                    for sq in score_queries:
                        pairs.append((sq, w))
                        owners.append((cid, wi, sq))
                pairs.append((question, pool[cid].content))
                owners.append((cid, -1, question))
            scores = ce.predict(pairs, batch_size=32)
            window_scores: dict = {}
            chunk_vs_question = {}
            for (cid, wi, sq), s in zip(owners, scores):
                if wi == -1:
                    chunk_vs_question[cid] = float(s)
                else:
                    window_scores[(cid, wi, sq)] = float(s)
            # followers (the next chunk) for every pool chunk, as retrieve_for_chat adds them
            nexts = {}
            for cid, c in pool.items():
                nxt = db.query(DocumentChunk).filter(DocumentChunk.paper_id == c.paper_id, DocumentChunk.chunk_index == c.chunk_index + 1).first()
                nexts[cid] = (nxt.id, nxt.content, nxt.character_start) if nxt else None
            starts = {cid: db.get(DocumentChunk, cid).character_start for cid in pool}
            extra = []
            for cid in plan["extra"]:
                c = db.get(DocumentChunk, cid)
                extra.append((c.id, c.content, c.character_start))
            reference = [c.chunk_id for c in retrieve_for_chat(db, [paper.id], queries, top_k=6 if extra else 8)]
            out[q["qid"]] = {
                "queries": queries, "question": question,
                "rankings": {k: [(c.chunk_id, c.rerank_score) for c in v] for k, v in rankings.items()},
                "legacy": legacy,
                "content": {cid: c.content for cid, c in pool.items()},
                "index": {cid: c.chunk_index for cid, c in pool.items()},
                "nwin": {cid: len(w) for cid, w in windows.items()},
                "window_scores": window_scores, "chunk_vs_question": chunk_vs_question,
                "nexts": nexts, "starts": starts, "extra": extra, "reference": reference,
            }
            print(q["qid"], len(pool), "chunks", len(pairs), "pairs", flush=True)
    finally:
        db.close()
    SCORES.write_bytes(pickle.dumps(out))


def rank(d: dict, *, pool_from: str = "rrf", window_query: str = "first", final: str = "max", top_k: int = 8) -> list[int]:
    """One ranking variant; returns chunk ids (top_k + followers) like retrieve_for_chat."""
    queries, question = d["queries"], d["question"]
    if pool_from == "question":
        order = [cid for cid, _ in d["rankings"][question]]
        best_chunk = dict(d["rankings"][question])
    else:
        fused, best_chunk = {}, {}
        for query in queries:
            for r, (cid, s) in enumerate(d["rankings"][query]):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
                if cid not in best_chunk or s > best_chunk[cid]:
                    best_chunk[cid] = s
        order = sorted(best_chunk, key=lambda cid: fused[cid], reverse=True)  # stable: insertion order on ties
    pool = order[:POOL]

    def wscore(cid, wi):
        if window_query == "first":
            return d["window_scores"][(cid, wi, queries[0])]
        if window_query == "question":
            return d["window_scores"][(cid, wi, question)]
        return max(d["window_scores"][(cid, wi, queries[0])], d["window_scores"][(cid, wi, question)])

    rescored = []
    for cid in pool:
        n = d["nwin"][cid]
        scores = [(wscore(cid, wi), wi) for wi in range(n)]
        ws, wi = max(scores, key=lambda t: t[0])  # first max on ties, like the loop in retrieve_for_chat
        tail = wi == n - 1 and n > 1
        chunk_score = d["chunk_vs_question"][cid] if final in ("max_q", "chunk_q", "sum_q") else best_chunk[cid]
        if final in ("max", "max_q"):
            s = max(ws, chunk_score)
            ends = tail and ws >= chunk_score
        elif final == "window":
            s, ends = ws, tail
        elif final == "chunk_q":
            s, ends = chunk_score, False
        else:  # sum_q
            s, ends = ws + chunk_score, tail
        rescored.append((cid, s, ends))
    rescored.sort(key=lambda t: t[1], reverse=True)
    selected = [cid for cid, _, _ in rescored[:top_k]]
    tails = {cid for cid, _, e in rescored if e}
    index = d["index"]
    keys = {index[c] for c in selected}
    followers = []
    for cid in selected[: top_k // 2]:
        nxt = d["nexts"][cid]
        if cid not in tails or nxt is None or index[cid] + 1 in keys:
            continue
        followers.append(nxt[0])
        keys.add(index[cid] + 1)
    return selected + followers


VARIANTS = {
    "current (rewrite windows, RRF pool, max)": dict(),
    "windows vs the question": dict(window_query="question"),
    "windows vs max(rewrite, question)": dict(window_query="max"),
    "windows vs question + chunk score vs question": dict(window_query="question", final="max_q"),
    "windows max + chunk score vs question": dict(window_query="max", final="max_q"),
    "question-only pool + windows vs question": dict(pool_from="question", window_query="question", final="max_q"),
    "windows vs question, window score only": dict(window_query="question", final="window"),
    "windows vs question + chunk vs question (sum)": dict(window_query="question", final="sum_q"),
    "whole-chunk score vs question only": dict(final="chunk_q"),
}


def evaluate() -> None:
    from app.config.database import SessionLocal
    from app.models.uploaded_paper import UploadedPaper
    from app.services.paper_structure_service import extract_structure_with_text

    data = pickle.loads(SCORES.read_bytes())
    paper_ids = json.loads(PAPER_IDS.read_text(encoding="utf-8"))
    questions = [q for q in load_questions("dev") if q["type"] != "not_in_paper"]
    db = SessionLocal()
    structures = {}
    for q in questions:
        if q["doc"] not in structures:
            structures[q["doc"]] = extract_structure_with_text(Path(db.get(UploadedPaper, paper_ids[q["doc"]]).storage_path))[0]
    db.close()

    def metrics(get_ids) -> dict:
        rows = []
        for q in questions:
            d = data[q["qid"]]
            extra_ids = [e[0] for e in d["extra"]]
            content = {**d["content"], **{e[0]: e[1] for e in d["extra"]}, **{n[0]: n[1] for n in d["nexts"].values() if n}}
            starts = {**d["starts"], **{e[0]: e[2] for e in d["extra"]}, **{n[0]: n[2] for n in d["nexts"].values() if n}}
            ids = get_ids(d, bool(extra_ids))
            ids = (extra_ids + [i for i in ids if i not in extra_ids])[:10]
            golds = [g for g in (q["gold_sentence"], q.get("gold_sentence_2")) if g]
            relevant = [[contains(content[i], g) for g in golds] for i in ids]
            hits = [any(r) for r in relevant]
            first = next((i for i, h in enumerate(hits) if h), None)
            sec = None
            if q.get("gold_section_index") is not None:
                s = structures[q["doc"]].sections[q["gold_section_index"]]
                sec = float(bool(ids) and s.char_start <= starts[ids[0]] < s.char_end)
            rows.append({"type": q["type"], "rr": 1 / (first + 1) if first is not None else 0.0, "sec": sec,
                         **{f"r{k}": len({gi for row in relevant[:k] for gi, ok in enumerate(row) if ok}) / len(golds) for k in KS}})
        return {"mrr": mean_ci([r["rr"] for r in rows]), "r1": mean_ci([r["r1"] for r in rows]), "r5": mean_ci([r["r5"] for r in rows]),
                "r8": mean_ci([r["r8"] for r in rows]), "sec": mean_ci([r["sec"] for r in rows if r["sec"] is not None]),
                "rr": [r["rr"] for r in rows],
                "by_type": {t: round(sum(r["rr"] for r in rows if r["type"] == t) / sum(r["type"] == t for r in rows), 3) for t in sorted({r["type"] for r in rows})}}

    same = sum(rank(data[q["qid"]], top_k=6 if data[q["qid"]]["extra"] else 8) == data[q["qid"]]["reference"] for q in questions)
    print(f"'current' reproduces retrieve_for_chat on {same}/{len(questions)} dev questions\n")
    results = {}
    f = lambda m: f"{m['value']:.3f}"  # noqa: E731
    for label, opts in VARIANTS.items():
        m = metrics(lambda d, has_extra, o=opts: rank(d, top_k=6 if has_extra else 8, **o))
        results[label] = m
        print(f"{label:50s} MRR {f(m['mrr'])} R@1 {f(m['r1'])} R@5 {f(m['r5'])} R@8 {f(m['r8'])} sec@1 {f(m['sec'])}")
    for which in ("question", "raw"):
        m = metrics(lambda d, has_extra, w=which: d["legacy"][d["question"] if w == "question" else list(d["legacy"])[-1]])
        results[f"plain retrieve_chunks top 8 ({which})"] = m
        print(f"{'plain retrieve_chunks top 8 (' + which + ')':50s} MRR {f(m['mrr'])} R@1 {f(m['r1'])} R@5 {f(m['r5'])} R@8 {f(m['r8'])} sec@1 {f(m['sec'])}")
    base = results["current (rewrite windows, RRF pool, max)"]["rr"]
    print("\npaired MRR difference vs current (95% CI):")
    import random
    rng = random.Random(7)
    for label, m in results.items():
        diffs = [a - b for a, b in zip(m["rr"], base)]
        boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000))
        print(f"  {label:50s} {sum(diffs) / len(diffs):+.3f} [{boots[50]:+.3f}, {boots[1949]:+.3f}]  by type: {m['by_type']}")
    (CACHE / "chat_search_variants_dev.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rr"} for k, v in results.items()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"scores": build_scores, "variants": evaluate}[sys.argv[1]]()
