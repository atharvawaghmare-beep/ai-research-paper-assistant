"""Phase 21: run every benchmark on one split and record the results.

    python eval/run_all.py --split dev|test [--base-url http://127.0.0.1:8000/api/v1]
                           [--skip-answer] [--label "Baseline"] [--with-regression] [--gold v1|v2]

Benchmarks (each skipped with "pending review" until its gold is frozen):
  classifier  eval/classifier  temporal split (dev = 2023, test = 2024-2025)
  sections    eval/sections    reviewed gold contents (no dev/test split: 20 documents, scored once per run)
  retrieval   eval/retrieval   reviewed questions, papers split dev (6) / test (4)
  answer      eval/answer      the same questions through POST /chat (fresh=true) — needs the backend running
  regression  eval/run_eval.py the 18 original chat cases (must stay 18/18), with --with-regression

Writes eval/results/<date>_<split>[_n].json and regenerates eval/RESULTS.md
from every results file. Integrity rule (Phase 21): tune only on dev; measure
test once per finished phase; never change the gold.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EVAL = Path(__file__).resolve().parent
BACKEND = EVAL.parent
sys.path.insert(0, str(EVAL))
sys.path.insert(0, str(BACKEND))

from common.stats import fmt  # noqa: E402

RESULTS = EVAL / "results"
GOLD_V2_QUESTIONS = EVAL / "gold_v2" / "data" / "questions.jsonl"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=BACKEND, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def run(split: str, base_url: str, skip_answer: bool, label: str, with_regression: bool, gold: str = "v1") -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"label": label, "date": time.strftime("%Y-%m-%d %H:%M"), "split": split, "git_commit": git_commit(), "gold": gold, "benchmarks": {}}
    from classifier import score as classifier

    print("[classifier]", flush=True)
    result = classifier.score(split, classifier.v1_predictor(), "v1")
    out["benchmarks"]["classifier"] = {"v1": result}
    (RESULTS / f"reliability_{split}_v1.svg").write_text(classifier.reliability_svg(result["reliability_labels"], f"v1 per-label calibration ({split})"), encoding="utf-8")
    v2 = classifier.v2_predictor()
    if v2 is not None:
        result_v2 = classifier.score(split, v2, "v2")
        out["benchmarks"]["classifier"]["v2"] = result_v2
        (RESULTS / f"reliability_{split}_v2.svg").write_text(classifier.reliability_svg(result_v2["reliability_labels"], f"v2 per-label calibration ({split})"), encoding="utf-8")

    from sections import score as sections

    if sections.GOLD.exists():
        print("[sections]", flush=True)
        out["benchmarks"]["sections"] = {"v1": sections.score(None, sections.v1_structure(), "v1")}
    else:
        out["benchmarks"]["sections"] = {"status": "pending review (eval/review/sections_review.csv)"}

    from retrieval import score as retrieval

    # --gold v2: the frozen gold-v2 questions (gold_v2/data/questions.jsonl) with
    # the normalization they were validated with; the classifier and sections
    # benchmarks have no v2 set and stay on v1. Default v1: unchanged.
    questions_path = GOLD_V2_QUESTIONS if gold == "v2" else None
    if gold == "v2":
        retrieval.GOLD_NORMALIZATION = "v2"
    if (questions_path or retrieval.QUESTIONS).exists():
        print("[retrieval]", flush=True)
        out["benchmarks"]["retrieval"] = {
            "chat": retrieval.score(split, "chat", questions_path=questions_path),
            "retrieve_chunks_top5": retrieval.score(split, "retrieve_chunks_top5", questions_path=questions_path),
        }
        if not skip_answer:
            from answer import score as answer

            print("[answer]", flush=True)
            out["benchmarks"]["answer"] = {"chat": answer.score(split, base_url, questions_path=questions_path)}
    elif gold == "v2":
        raise SystemExit(f"{GOLD_V2_QUESTIONS} not found — gold v2 is not frozen yet (eval/gold_v2/import_v2.py)")
    else:
        out["benchmarks"]["retrieval"] = {"status": "pending review (eval/review/questions_review.csv)"}
        out["benchmarks"]["answer"] = {"status": "pending review (eval/review/questions_review.csv)"}

    if with_regression:
        print("[regression: 18 original chat cases]", flush=True)
        # The child gets this process's import path, so it sees the same
        # packages when the interpreter's own site-packages lack them.
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        report_path = EVAL / "report.json"
        before = report_path.stat().st_mtime if report_path.exists() else None
        proc = subprocess.run([sys.executable, str(EVAL / "run_eval.py"), "--base-url", base_url], cwd=BACKEND, capture_output=True, text=True, env=env)
        if report_path.exists() and report_path.stat().st_mtime != before:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            failed = [{"id": c["id"], "detail": c.get("detail")} for c in report.get("cases", []) if not c.get("passed")]
            out["benchmarks"]["regression"] = {"passed": report["passed"], "total": report["total_cases"], "exit_code": proc.returncode, "failed": failed}
        else:  # recorded, never fatal: the benchmark results above are still saved
            out["benchmarks"]["regression"] = {"error": (proc.stderr or proc.stdout or "no report written")[-600:], "exit_code": proc.returncode}
    return out


def save(result: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y-%m-%d')}_{result['split']}" + ("_goldv2" if result.get("gold") == "v2" else "")
    path, n = RESULTS / f"{stem}.json", 2
    while path.exists():
        path, n = RESULTS / f"{stem}_{n}.json", n + 1
    slim = json.loads(json.dumps(result))
    for bench in slim["benchmarks"].values():
        for system in bench.values():
            if isinstance(system, dict):
                for key in ("per_question", "per_document"):
                    system.pop(key, None)
    path.write_text(json.dumps(slim, indent=1), encoding="utf-8")
    (path.with_suffix(".details.json")).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return path


def write_results_md() -> None:
    runs, comparisons = [], []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name.endswith(".details.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "benchmarks" in data:
            runs.append(data)
        elif "metrics" in data:  # paired comparisons written by compare_runs.py
            comparisons.append(data)
    lines = [
        "# Evaluation results",
        "",
        "Generated by `python eval/run_all.py` — do not edit by hand. Rules (Phase 21): the gold data is frozen; tuning uses",
        "only the dev split; test is measured once per finished phase; numbers are point estimates with bootstrap 95% CIs.",
        "",
    ]
    for run_ in runs:
        gold_note = " · gold v2 (classifier and sections on v1)" if run_.get("gold") == "v2" else ""
        lines += [f"## {run_['label']} — {run_['split']}{gold_note} ({run_['date']}, commit {run_['git_commit']})", ""]
        b = run_["benchmarks"]
        systems = {k: v for k, v in b.get("classifier", {}).items() if isinstance(v, dict) and "macro_f1" in v}
        if systems:
            names = list(systems)
            n_papers = next(iter(systems.values()))["papers"]
            rows_ = [
                ("micro F1", "micro_f1"), ("macro F1", "macro_f1"), ("samples F1", "samples_f1"),
                ("primary accuracy@1", "primary_accuracy_at_1"), ("ECE (labels)", "ece_labels"), ("ECE (top-1)", "ece_top1"),
                ("Hamming loss", "hamming_loss"), ("subset accuracy", "subset_accuracy"),
            ]
            lines += [
                f"**Classifier** (temporal split, {n_papers} papers; " + " vs ".join(names) + ")",
                "",
                "| metric | " + " | ".join(names) + " |",
                "|---|" + "---|" * len(names),
                *[f"| {label} | " + " | ".join(fmt(systems[n][key]) for n in names) + " |" for label, key in rows_],
                f"| overlap slice macro F1 ({systems[names[0]]['overlap_slice']['papers']} papers) | " + " | ".join(fmt(systems[n]["overlap_slice"]["macro_f1"]) for n in names) + " |",
                "| overlap slice primary acc@1 | " + " | ".join(fmt(systems[n]["overlap_slice"]["primary_accuracy_at_1"]) for n in names) + " |",
                "",
                "| label | support | " + " | ".join(f"{n} P / R / F1" for n in names) + " |",
                "|---|---|" + "---|" * len(names),
                *[
                    f"| {lab} | {systems[names[0]]['per_label'][lab]['support']} | "
                    + " | ".join(
                        f"{systems[n]['per_label'][lab]['precision']:.3f} / {systems[n]['per_label'][lab]['recall']:.3f} / {systems[n]['per_label'][lab]['f1']:.3f}"
                        for n in names
                    )
                    + " |"
                    for lab in systems[names[0]]["per_label"]
                ],
                "",
            ]
        for name in ("sections", "retrieval", "answer"):
            bench = b.get(name, {})
            if "status" in bench:
                lines += [f"**{name.capitalize()}**: {bench['status']}", ""]
        s = b.get("sections", {}).get("v1")
        if s:
            lines += [
                f"**Section detection** (v1, {s['documents']} documents)",
                "",
                "| scope | precision | recall | F1 | boundary accuracy (±1 line) |",
                "|---|---|---|---|---|",
                *[f"| {scope} | {fmt(s[f'{scope}_precision'])} | {fmt(s[f'{scope}_recall'])} | {fmt(s[f'{scope}_f1'])} | {fmt(s[f'{scope}_boundary_accuracy'])} |" for scope in ("level1", "all")],
                "",
            ]
        r = b.get("retrieval", {})
        if "chat" in r:
            lines += [
                "**Retrieval**",
                "",
                "| system | questions | R@1 | R@3 | R@5 | R@8 | MRR | nDCG@8 | section acc@1 |",
                "|---|---|---|---|---|---|---|---|---|",
                *[
                    f"| {sys_} | {res['questions']} | {fmt(res['recall@1'])} | {fmt(res['recall@3'])} | {fmt(res['recall@5'])} | {fmt(res['recall@8'])} | {fmt(res['mrr'])} | {fmt(res['ndcg@8'])} | {fmt(res['section_accuracy@1'])} |"
                    for sys_, res in r.items()
                ],
                "",
                "| type (chat) | n | R@5 | MRR | section acc@1 |",
                "|---|---|---|---|---|",
                *[f"| {t} | {v['n']} | {fmt(v['recall@5'])} | {fmt(v['mrr'])} | {fmt(v['section_accuracy@1'])} |" for t, v in r["chat"]["by_type"].items()],
                "",
            ]
            legacy = r.get("retrieve_chunks_top5")
            if legacy and r["chat"]["mrr"]["value"] < legacy["mrr"]["value"]:
                version = r["chat"].get("retrieval_index_version", "v1")
                if run_["split"] == "test":
                    lines += [
                        f"**Finding:** chat retrieval ({version}) MRR {r['chat']['mrr']['value']:.3f} is below plain `retrieve_chunks` top 5 "
                        f"({legacy['mrr']['value']:.3f}) on test — query rewriting / window re-ranking over-fitted to dev. Next improvement; "
                        "it is not tuned on test.",
                        "",
                    ]
                else:
                    lines += [
                        f"**Finding:** chat retrieval ({version}) MRR {r['chat']['mrr']['value']:.3f} is below plain `retrieve_chunks` top 5 "
                        f"({legacy['mrr']['value']:.3f}) on {run_['split']} as well.",
                        "",
                    ]
        a = b.get("answer", {}).get("chat")
        if a:
            lines += [
                f"**Answers** (chat, {a['questions']} questions: {a['answerable']} answerable, {a['not_in_paper']} not in paper)",
                "",
                "| metric | value [95% CI] |",
                "|---|---|",
                f"| key-fact share | {fmt(a['key_fact_share'])} |",
                f"| all key facts | {fmt(a['all_key_facts'])} |",
                f"| LLM judge (0-2) | {fmt(a['judge_score_0_2'])} |",
                f"| citation precision | {fmt(a['citation_precision'])} |",
                f"| citation recall | {fmt(a['citation_recall'])} |",
                f"| unsupported numbers (must be 0) | {a['faithfulness_unsupported_numbers']['value']} |",
                f"| refusal precision | {fmt(a['refusal']['precision'])} |",
                f"| refusal recall | {fmt(a['refusal']['recall'])} |",
                f"| refusal F1 | {fmt(a['refusal']['f1'])} |",
                "",
            ]
        reg = b.get("regression")
        if reg and "passed" in reg:
            failed = ", ".join(c["id"] for c in reg.get("failed", []))
            lines += [f"**Regression (18 original chat cases)**: {reg['passed']}/{reg['total']}" + (f" (failed: {failed})" if failed else ""), ""]
        elif reg:
            lines += ["**Regression (18 original chat cases)**: did not run (see the results file)", ""]
    for c in comparisons:
        names = {"mrr": "MRR", "recall@5": "Recall@5", "section_accuracy@1": "section accuracy@1", "key_fact_share": "key-fact share", "citation_precision": "citation precision", "refusal_f1": "refusal F1"}
        ref = c.get("reference_retrieve_chunks_top5", {})
        lines += [
            f"## Paired comparison — {c['split']}: {c['B']['label']} vs {c['A']['label']}",
            "",
            "Same questions for both; bootstrap over questions (1,000 resamples, seed 21), difference = B − A (`eval/compare_runs.py`).",
            "",
            "| metric | A | B | B − A [95% CI] | plain retrieve_chunks top 5 (reference) |",
            "|---|---|---|---|---|",
            *[
                f"| {names.get(k, k)} | {v['A']:.3f} | {v['B']:.3f} | {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {ref[k]:.3f} |"
                if k in ref else f"| {names.get(k, k)} | {v['A']:.3f} | {v['B']:.3f} | {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | — |"
                for k, v in c["metrics"].items()
            ],
            f"| unsupported numbers | {c['unsupported_numbers']['A']} | {c['unsupported_numbers']['B']} | | |",
            "",
        ]
        if "phase26_acceptance" in c:
            lines += [
                "**Phase 26 acceptance (owner's rule, 2026-10-16)** — switch RETRIEVAL_INDEX_VERSION to v2 only if all hold:",
                "",
                "| criterion | value | result |",
                "|---|---|---|",
                *[f"| {x['criterion']} | {x['value']} | {'pass' if x['passed'] else '**fail**'} |" for x in c["phase26_acceptance"]],
                "",
                f"**Decision:** {'switch to v2' if c['switch_to_v2'] else 'keep v1 as the default'}.",
                "",
            ]
    (EVAL / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--skip-answer", action="store_true")
    parser.add_argument("--with-regression", action="store_true")
    parser.add_argument("--label", default="Run")
    parser.add_argument("--gold", choices=["v1", "v2"], default="v1", help="answer key for retrieval + answers (default v1)")
    args = parser.parse_args()
    result = run(args.split, args.base_url, args.skip_answer, args.label, args.with_regression, args.gold)
    path = save(result)
    write_results_md()
    print(f"saved {path} and eval/RESULTS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
