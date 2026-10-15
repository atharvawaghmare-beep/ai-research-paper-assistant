"""Paired comparison of two recorded runs on the SAME split (same frozen
questions): bootstrap over questions — each resample is scored for both systems
and the difference (B − A) taken, 1,000 resamples, seed 21 (common/stats).

    python eval/compare_runs.py <run A>.details.json <run B>.details.json --out results/<name>_paired.json
                                [--phase26-acceptance]

Metrics: MRR, Recall@5, section accuracy@1 (retrieval, chat); key-fact share,
citation precision (mean over answers with cited sentences), refusal F1
(answers; positives = not-in-paper questions, predicted = refused). Also the
plain retrieve_chunks top 5 of run A as a reference row.

--phase26-acceptance applies the owner's switch rule for RETRIEVAL_INDEX_VERSION
(2026-10-16): all must hold on test — MRR >= 0.60 with its paired-difference CI
above 0; Recall@5 >= 0.76; section accuracy@1 >= 0.60; key-fact share drops by at
most 0.03; citation precision >= 0.90; unsupported numbers = 0; refusal F1 drops by
at most 0.05; 18/18 regression cases (one LLM-variance failure may be re-run once).
Nothing here reads or changes the gold.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL))
from common.stats import bootstrap_ci  # noqa: E402


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def _citation_precision(rows):
    return _mean([r["supported_citations"] / r["cited_sentences"] for r in rows if r.get("cited_sentences")])


def _refusal_f1(rows):
    tp = sum((not r["answerable"]) and r["refused"] for r in rows)
    predicted = sum(bool(r["refused"]) for r in rows)
    positives = sum(not r["answerable"] for r in rows)
    p = tp / predicted if predicted else 0.0
    rc = tp / positives if positives else 0.0
    return 2 * p * rc / (p + rc) if p + rc else 0.0


METRICS = {
    "mrr": ("retrieval", lambda rows: _mean([r["rr"] for r in rows])),
    "recall@5": ("retrieval", lambda rows: _mean([r["recall@5"] for r in rows])),
    "section_accuracy@1": ("retrieval", lambda rows: _mean([r["section_acc@1"] for r in rows])),
    "key_fact_share": ("answer", lambda rows: _mean([r["key_fact_share"] for r in rows if r["answerable"]])),
    "citation_precision": ("answer", _citation_precision),
    "refusal_f1": ("answer", _refusal_f1),
}


def _rows(run: dict, kind: str, system: str = "chat") -> dict[str, dict]:
    return {r["qid"]: r for r in run["benchmarks"][kind][system]["per_question"]}


def compare(path_a: Path, path_b: Path) -> dict:
    a, b = (json.loads(p.read_text(encoding="utf-8")) for p in (path_a, path_b))
    if a["split"] != b["split"]:
        raise SystemExit("runs are on different splits")
    out = {"split": a["split"], "A": {"file": path_a.name, "label": a["label"]}, "B": {"file": path_b.name, "label": b["label"]}, "metrics": {}}
    for name, (kind, fn) in METRICS.items():
        ra, rb = _rows(a, kind), _rows(b, kind)
        ids = sorted(set(ra) & set(rb))
        xa, xb = [ra[q] for q in ids], [rb[q] for q in ids]
        lo, hi = bootstrap_ci(len(ids), lambda idx: fn([xb[i] for i in idx]) - fn([xa[i] for i in idx]))
        out["metrics"][name] = {"A": round(fn(xa), 3), "B": round(fn(xb), 3), "difference": round(fn(xb) - fn(xa), 3), "ci95": [round(lo, 3), round(hi, 3)], "n": len(ids)}
    legacy = _rows(a, "retrieval", "retrieve_chunks_top5")
    out["reference_retrieve_chunks_top5"] = {"mrr": round(_mean([r["rr"] for r in legacy.values()]), 3), "recall@5": round(_mean([r["recall@5"] for r in legacy.values()]), 3), "section_accuracy@1": round(_mean([r["section_acc@1"] for r in legacy.values()]), 3)}
    out["unsupported_numbers"] = {"A": a["benchmarks"]["answer"]["chat"]["faithfulness_unsupported_numbers"]["value"], "B": b["benchmarks"]["answer"]["chat"]["faithfulness_unsupported_numbers"]["value"]}
    out["regression"] = {"A": a["benchmarks"].get("regression"), "B": b["benchmarks"].get("regression")}
    return out


def phase26_acceptance(c: dict) -> list[dict]:
    m = c["metrics"]
    reg = c["regression"]["B"] or {}
    failed_cases = len(reg.get("failed", [])) if "failed" in reg else (reg.get("total", 18) - reg.get("passed", 0))
    checks = [
        ("MRR >= 0.60", m["mrr"]["B"] >= 0.60, f"{m['mrr']['B']:.3f}"),
        ("MRR paired difference CI above 0", m["mrr"]["ci95"][0] > 0, f"{m['mrr']['difference']:+.3f} {m['mrr']['ci95']}"),
        ("Recall@5 >= 0.76", m["recall@5"]["B"] >= 0.76, f"{m['recall@5']['B']:.3f}"),
        ("section accuracy@1 >= 0.60", m["section_accuracy@1"]["B"] >= 0.60, f"{m['section_accuracy@1']['B']:.3f}"),
        ("key-fact share drops by at most 0.03", m["key_fact_share"]["difference"] >= -0.03, f"{m['key_fact_share']['difference']:+.3f}"),
        ("citation precision >= 0.90", m["citation_precision"]["B"] >= 0.90, f"{m['citation_precision']['B']:.3f}"),
        ("unsupported numbers = 0", c["unsupported_numbers"]["B"] == 0, str(c["unsupported_numbers"]["B"])),
        ("refusal F1 drops by at most 0.05", m["refusal_f1"]["difference"] >= -0.05, f"{m['refusal_f1']['difference']:+.3f}"),
        (
            "18/18 regression cases (a single failure may be re-run once)",
            reg.get("passed") == reg.get("total") == 18,
            f"{reg.get('passed')}/{reg.get('total')}" + (f", {failed_cases} failing — more than one, so no re-run" if failed_cases > 1 else ""),
        ),
    ]
    return [{"criterion": name, "passed": bool(ok), "value": value} for name, ok, value in checks]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase26-acceptance", action="store_true")
    args = parser.parse_args()
    result = compare(args.run_a, args.run_b)
    if args.phase26_acceptance:
        result["phase26_acceptance"] = phase26_acceptance(result)
        result["switch_to_v2"] = all(c["passed"] for c in result["phase26_acceptance"])
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
