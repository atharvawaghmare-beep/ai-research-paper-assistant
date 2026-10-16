# Gold v2 — second, human-built answer key

**Status: source data only — NOT validated, NOT repaired, NOT frozen yet.** The frozen v1 gold
(`eval/retrieval/…`, `eval/sections/data/gold.json`) is untouched; v2 is an additional, separate
answer key.

## Provenance
- `source.csv` — written by a team member with the help of an external AI (not Claude), from the
  10 benchmark PDFs in `eval/corpus/pdfs/`. Copied here **unchanged** on 2026-10-17
  (SHA-256 `fb245561781f9b30aea7100d0a2a08d81d733c0521c17f37a8b1ed7251d8cf1d`).
- `teammate_qc_log.json` — that AI's own quality log, kept as delivered.

## Contents of `source.csv`
250 rows: 10 papers × (20 answerable + 5 `not_in_paper`), same dev/test split as v1
(dev: adam, coding-agents, densenet, resnet, team-report, unet; test: bert, faster-rcnn,
matrixformer, node2vec). Per paper: factual_number 3, method_definition 3, table_value 2,
figure_caption 3, paraphrase 3, section_scoped 3, typo 1, multi_hop 2, not_in_paper 5.
Columns: `paper,split,type,question,answer,key_facts,page,section,gold_sentence,page_2,gold_sentence_2`
(`key_facts` separated by ` | `).

## Pre-check (read-only, 2026-10-17, before any tooling existed)
Every gold sentence was compared with the PDF text (whitespace, ligatures, sub/superscripts and
line-break hyphens normalized):
- 124 of 200 answerable rows correct.
- 36 rows: the "gold sentence" is a page-text dump (> 600 chars; two-column or figure text), not
  the supporting sentence.
- 40 further rows: one or more key facts do not occur in the gold sentence (reworded, or the
  sentence is cut off).
- No gold sentence is invented — every non-dump gold sentence occurs in its PDF.
- All 50 `not_in_paper` questions are genuinely not answered by their papers; they are mostly
  "easy" refusals (cost in dollars, energy in kWh, software licence, accuracy on an unrelated
  benchmark), so refusal scores on v2 will be optimistic.

## Next steps (planned)
1. Validator + freeze tooling (`validate_v2.py`, `import_v2.py`, `run_all.py --gold v2`) — Claude CLI.
2. Repair of the rows the validator lists, and the freeze — Codex, as the independent agent.
3. Scores on gold v1 vs gold v2 side by side — Claude CLI.
