"""Phase 21 retrieval/answer benchmark: generate CANDIDATE questions for review.

Nothing written here is gold until the team has reviewed it
(eval/review/questions_review.csv -> eval/review/import_review.py).

Per paper (the 'retrieval' documents of eval/corpus/manifest.json):
- the main text comes from paper_structure_service (references/appendix cut),
  split into sentences, each with its page and section;
- sentences are sampled (fixed seed) for each question type and the local LLM
  (llm_service, JSON mode) writes one question whose answer is that sentence,
  plus a short answer and the key facts a correct answer must contain;
- checks in code: every key fact must occur in the gold sentence (others are
  dropped); a 'paraphrase' question may share at most 2 content words with its
  gold sentence (one retry with feedback, otherwise flagged); 'typo' questions
  get a deterministic typo; 'not_in_paper' questions are written from the
  title, contents and abstract and are flagged for the reviewers to confirm
  that the paper really doesn't answer them.

Question types (Phase 21 design): factual_number, method_definition,
table_value, figure_caption, paraphrase, typo, multi_hop, section_scoped,
not_in_paper (>= 15%).

Usage (from backend/, Ollama running):  python eval/retrieval/generate_candidates.py
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
BACKEND = EVAL.parent
sys.path.insert(0, str(BACKEND))

from app.services.chunking_service import PAGE_SEPARATOR  # noqa: E402
from app.services.llm_service import LLMGenerationError, generate_chat_completion  # noqa: E402
from app.services.paper_structure_service import extract_structure_with_text, section_text  # noqa: E402

PDFS = EVAL / "corpus" / "pdfs"
REVIEW = EVAL / "review" / "questions_review.csv"
SPLIT_FILE = HERE / "split.json"
SEED = 20261014
PER_TYPE = {
    "factual_number": 3,
    "method_definition": 3,
    "table_value": 3,
    "figure_caption": 3,
    "paraphrase": 3,
    "typo": 2,
    "multi_hop": 2,
    "section_scoped": 3,
    "not_in_paper": 5,
}
COLUMNS = [
    "qid", "doc", "split", "type", "question", "answer", "key_facts",
    "gold_page", "gold_section", "gold_sentence", "gold_page_2", "gold_section_2", "gold_sentence_2",
    "context", "generator_flags",
    "decision", "edited_question", "edited_answer", "edited_key_facts", "edited_gold_sentence", "edited_gold_page",
    "reviewer", "notes",
]
STOPWORDS = set(
    "a an the of to in on for and or with by from at as is are was were be been being this that these those it its "
    "we our they their which what how why when where who whom does do did can could would should may might will "
    "than then there here into over under between about after before such using use used based also more most other "
    "each both all any some only not no yes".split()
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s?%|\d+\.\d+|\b\d{2,}\b")
_METHOD_RE = re.compile(r"\b(we propose|we introduce|we present|is defined as|we define|consists of|we use|is computed|is trained|we train|we adopt|is a (?:novel|simple|new))\b", re.I)
_CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.)\s*\d+[.:]", re.I)
_TABLE_CAPTION_RE = re.compile(r"^\s*Table\s*\d+[.:]?", re.I)

QUESTION_PROMPT = (
    "You write evaluation questions for a research-paper question-answering system. You get one passage "
    "(the GOLD sentence, with a little context) from the paper. Write ONE question that a reader could ask and "
    "that is answered by the GOLD sentence itself. Reply with JSON only: "
    '{"question": "...", "answer": "a short correct answer taken from the GOLD sentence", '
    '"key_facts": ["1-3 short exact phrases or numbers copied from the GOLD sentence that a correct answer must contain"]}'
)
TYPE_INSTRUCTIONS = {
    "factual_number": "Ask for the specific number/value stated in the GOLD sentence.",
    "method_definition": "Ask what the method/technique/term in the GOLD sentence is or how it works.",
    "table_value": "The GOLD line is a row of a table (its caption is in the context). Ask for one value in that row, naming the row and column in words.",
    "figure_caption": "The GOLD text is a figure caption. Ask what the figure shows or illustrates.",
    "paraphrase": "Ask about the GOLD sentence's content WITHOUT reusing its words: use synonyms and describe the idea in different terms. Do not copy any distinctive word from the GOLD sentence.",
    "section_scoped": 'Start the question with "In the {section} section," and ask about the GOLD sentence.',
}
MULTI_HOP_PROMPT = (
    "You write evaluation questions for a research-paper question-answering system. You get TWO sentences from "
    "different parts of the same paper. Write ONE question whose full answer needs information from BOTH sentences "
    "(e.g. compare two numbers, or connect a method with its result). Reply with JSON only: "
    '{"question": "...", "answer": "...", "key_facts": ["1-4 short exact phrases or numbers copied from the two sentences"]}'
)
NOT_IN_PAPER_PROMPT = (
    "You write evaluation questions for a research-paper question-answering system. Given a paper's title, its "
    "contents and its abstract, write {n} specific questions a reader might plausibly ask about THIS paper that the "
    "paper does NOT answer (for example: hardware or GPU model used, programming language, training cost in money, "
    "results on a dataset it does not use, comparisons it does not run, deployment details). They must sound "
    'natural and on-topic. Reply with JSON only: {{"questions": ["...", "..."]}}'
)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9\-]{2,}", text.lower()) if w not in STOPWORDS}


def is_prose(text: str) -> bool:
    tokens = text.split()
    words = [t for t in tokens if re.fullmatch(r"[A-Za-z][A-Za-z\-']{2,}[.,;:]?", t)]
    return len(words) >= 6 and len(words) >= 0.6 * len(tokens)


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("−", "-")).lower()


def page_of(offset: int, starts: list[int]) -> int:
    return max(i for i, s in enumerate(starts) if s <= offset) + 1


def paper_units(pdf: Path) -> tuple[dict, list[dict], list[dict]]:
    """Sentences and lines of the main text with page and section."""
    structure, full_text = extract_structure_with_text(pdf)
    starts, cursor = [], 0
    for block in full_text.split(PAGE_SEPARATOR):
        starts.append(cursor)
        cursor += len(block) + len(PAGE_SEPARATOR)
    sentences, lines = [], []
    for index, section in enumerate(structure.sections):
        text = section_text(full_text, section)
        base = section.char_start
        for match in re.finditer(r"[^\n]+", text):
            line = match.group(0).strip()
            if line:
                lines.append({"text": line, "page": page_of(base + match.start(), starts), "section": section.title, "section_index": index})
        # Flatten line breaks (and words hyphenated across lines) while keeping,
        # for every character of the flat text, its offset in full_text — so a
        # sentence's page is exact even in long sections.
        flat_chars, offsets = [], []
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "-" and i + 1 < len(text) and text[i + 1] == "\n" and i + 2 < len(text) and text[i + 2].islower():
                i += 2
                continue
            if ch.isspace():
                if flat_chars and flat_chars[-1] != " ":
                    flat_chars.append(" ")
                    offsets.append(base + i)
                i += 1
                continue
            flat_chars.append(ch)
            offsets.append(base + i)
            i += 1
        flat = "".join(flat_chars)
        cursor = 0
        for sentence in _SENTENCE_RE.split(flat):
            start = flat.find(sentence, cursor)
            cursor = start + len(sentence) if start >= 0 else cursor
            sentence = sentence.strip()
            if 40 <= len(sentence) <= 420 and start >= 0:
                sentences.append({"text": sentence, "page": page_of(offsets[start], starts), "section": section.title, "section_index": index})
    meta = {"title": None, "contents": [s.title for s in structure.sections], "abstract": section_text(full_text, structure.sections[0])[:1500] if structure.sections else ""}
    return meta, sentences, lines


def ask_json(system: str, user: str) -> dict | None:
    for _ in range(2):
        try:
            data = json.loads(generate_chat_completion([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=True, temperature=0.3))
            if isinstance(data, dict):
                return data
        except (LLMGenerationError, ValueError):
            continue
    return None


def make_typo(question: str, rng: random.Random) -> str | None:
    words = [w for w in re.findall(r"[a-z]{6,}", question) if w not in STOPWORDS]
    if not words:
        return None
    word = max(words, key=len)
    i = rng.randrange(1, len(word) - 2)
    typo = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    return question.replace(word, typo, 1)


def candidate_from(kind: str, unit: dict, context: str, meta_title: str) -> tuple[dict | None, list[str]]:
    flags: list[str] = []
    instruction = TYPE_INSTRUCTIONS[kind].format(section=re.sub(r"^\s*[\dIVXLC]+\.?\s*", "", unit["section"]))
    user = f'Paper: "{meta_title}"\nSection: {unit["section"]} (page {unit["page"]})\nContext: {context}\nGOLD: {unit["text"]}\n\n{instruction}'
    data = ask_json(QUESTION_PROMPT, user)
    if not data or not str(data.get("question", "")).strip():
        return None, ["generation_failed"]
    if kind == "paraphrase" and len(content_words(data["question"]) & content_words(unit["text"])) > 2:
        retry = ask_json(QUESTION_PROMPT, user + f"\n\nYour question shared these words with GOLD: {sorted(content_words(data['question']) & content_words(unit['text']))}. Rewrite it with none of them.")
        if retry and str(retry.get("question", "")).strip():
            data = retry
        if len(content_words(data["question"]) & content_words(unit["text"])) > 2:
            flags.append("paraphrase_shares_words")
    facts = [str(f).strip() for f in (data.get("key_facts") or []) if str(f).strip()]
    kept = [f for f in facts if norm(f) in norm(unit["text"])]
    if not kept:
        # The model answered from the context instead of the GOLD sentence: one retry, told so.
        retry = ask_json(
            QUESTION_PROMPT,
            user + "\n\nYour previous question was not answered by the GOLD sentence itself. Write a question whose "
            "answer is stated IN the GOLD sentence, and copy the key facts exactly from it.",
        )
        if retry and str(retry.get("question", "")).strip():
            retry_facts = [str(f).strip() for f in (retry.get("key_facts") or []) if str(f).strip()]
            retry_kept = [f for f in retry_facts if norm(f) in norm(unit["text"])]
            if retry_kept:
                data, facts, kept = retry, retry_facts, retry_kept
                flags.append("regenerated_answer_not_in_gold")
    if len(kept) < len(facts):
        flags.append(f"dropped_{len(facts) - len(kept)}_key_facts_not_in_gold")
    if not kept:
        flags.append("answer_not_in_gold")
    return {"question": data["question"].strip(), "answer": str(data.get("answer", "")).strip(), "key_facts": kept}, flags


def main() -> int:
    if REVIEW.exists():
        print(f"{REVIEW} exists — it may hold review work; refusing to overwrite.", file=sys.stderr)
        return 1
    manifest = json.loads((EVAL / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    docs = [d for d in manifest["documents"] if "retrieval" in d["benchmarks"]]
    rng = random.Random(SEED)
    keys = [d["key"] for d in docs]
    test = sorted(random.Random(SEED).sample(keys, 4))
    split = {"seed": SEED, "rule": "4 of the 10 papers drawn at random for test, the other 6 dev", "test": test, "dev": sorted(set(keys) - set(test))}
    SPLIT_FILE.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for doc in docs:
        meta, sentences, lines = paper_units(PDFS / f"{doc['key']}.pdf")
        title = doc["title"]
        print(f"{doc['key']}: {len(sentences)} sentences, {len(lines)} lines", flush=True)
        used: set[str] = set()

        def pick(pool, n):
            pool = [u for u in pool if u["text"] not in used]
            chosen = rng.sample(pool, min(n, len(pool)))
            used.update(u["text"] for u in chosen)
            return chosen

        def context_of(unit):
            same = [s["text"] for s in sentences if s["section_index"] == unit["section_index"]]
            i = same.index(unit["text"]) if unit["text"] in same else 0
            return " ".join(same[max(0, i - 1) : i + 2])[:700]

        # Prose only: text extracted from charts/plots ("(1e4) error (%) plain-18 0 10 20 ...") is not a sentence.
        prose = [s for s in sentences if is_prose(s["text"]) and not _CAPTION_RE.match(s["text"])]
        numbered = [s for s in prose if _NUMBER_RE.search(s["text"])]
        methods = [s for s in prose if _METHOD_RE.search(s["text"])]
        informative = [s for s in prose if len(s["text"].split()) >= 15]
        captions = []
        for i, line in enumerate(lines):
            if _CAPTION_RE.match(line["text"]):
                text = line["text"]
                j = i + 1
                while j < len(lines) and len(text) < 300 and lines[j]["page"] == line["page"] and not text.rstrip().endswith("."):
                    text += " " + lines[j]["text"]
                    j += 1
                captions.append({**line, "text": text.strip()})
        # Table rows: PDF text puts table cells on separate lines, so a row is a
        # short row-label line followed by >= 2 numeric cell lines, within 40
        # lines of a "Table N" caption. The gold is those consecutive lines as
        # they appear in the text (so it is verbatim paper text by construction).
        table_rows = []
        numeric = re.compile(r"^[\s±+\-−]*\d[\d.,%±+\-−\s()×x/]*$")
        for i, line in enumerate(lines):
            text = line["text"]
            if not (re.search(r"[A-Za-z]", text) and len(text) <= 40 and not numeric.match(text)):
                continue
            cells, j = [], i + 1
            while j < len(lines) and len(cells) < 8 and numeric.match(lines[j]["text"]) and lines[j]["page"] == line["page"]:
                cells.append(lines[j]["text"])
                j += 1
            if len(cells) < 2:
                continue
            caption = next(
                (lines[k]["text"] for k in range(max(0, i - 40), min(len(lines), i + 40)) if _TABLE_CAPTION_RE.match(lines[k]["text"]) and lines[k]["page"] == line["page"]),
                "",
            )
            if caption:
                table_rows.append({**line, "text": " ".join([text, *cells]), "caption": caption})

        plan = [
            ("factual_number", pick(numbered, PER_TYPE["factual_number"])),
            ("method_definition", pick(methods or informative, PER_TYPE["method_definition"])),
            ("table_value", pick(table_rows, PER_TYPE["table_value"])),
            ("figure_caption", pick(captions, PER_TYPE["figure_caption"])),
            ("paraphrase", pick(informative, PER_TYPE["paraphrase"])),
            ("section_scoped", pick(informative, PER_TYPE["section_scoped"])),
        ]
        n = 0
        typo_sources = []
        for kind, units in plan:
            for unit in units:
                context = f'Table caption: {unit["caption"]}' if kind == "table_value" else context_of(unit)
                candidate, flags = candidate_from(kind, unit, context, title)
                if candidate is None:
                    continue
                n += 1
                row = {
                    "qid": f"{doc['key']}-{n:02d}", "doc": doc["key"], "split": "test" if doc["key"] in test else "dev", "type": kind,
                    "question": candidate["question"], "answer": candidate["answer"], "key_facts": " | ".join(candidate["key_facts"]),
                    "gold_page": unit["page"], "gold_section": unit["section"], "gold_sentence": unit["text"],
                    "context": context, "generator_flags": " ".join(flags),
                }
                rows.append(row)
                if kind in ("factual_number", "method_definition"):
                    typo_sources.append(row)
        for source in rng.sample(typo_sources, min(PER_TYPE["typo"], len(typo_sources))):
            typo = make_typo(source["question"], rng)
            if typo and typo != source["question"]:
                n += 1
                rows.append({**source, "qid": f"{doc['key']}-{n:02d}", "type": "typo", "question": typo, "generator_flags": f"typo_of_{source['qid']}"})
        for _ in range(PER_TYPE["multi_hop"]):
            pool = [s for s in informative if s["text"] not in used]
            if len(pool) < 2:
                break
            a = rng.choice(pool)
            others = [s for s in pool if s["section_index"] != a["section_index"]] or [s for s in pool if s is not a]
            b = rng.choice(others)
            used.update({a["text"], b["text"]})
            data = ask_json(MULTI_HOP_PROMPT, f'Paper: "{title}"\nSentence 1 ({a["section"]}, p.{a["page"]}): {a["text"]}\nSentence 2 ({b["section"]}, p.{b["page"]}): {b["text"]}')
            if not data or not str(data.get("question", "")).strip():
                continue
            facts = [str(f).strip() for f in (data.get("key_facts") or []) if norm(str(f)) in norm(a["text"] + b["text"])]
            n += 1
            rows.append({
                "qid": f"{doc['key']}-{n:02d}", "doc": doc["key"], "split": "test" if doc["key"] in test else "dev", "type": "multi_hop",
                "question": data["question"].strip(), "answer": str(data.get("answer", "")).strip(), "key_facts": " | ".join(facts),
                "gold_page": a["page"], "gold_section": a["section"], "gold_sentence": a["text"],
                "gold_page_2": b["page"], "gold_section_2": b["section"], "gold_sentence_2": b["text"],
                "context": "", "generator_flags": "" if facts else "no_key_facts",
            })
        data = ask_json(
            NOT_IN_PAPER_PROMPT.format(n=PER_TYPE["not_in_paper"] + 1),
            f'Title: "{title}"\nContents: {"; ".join(meta["contents"])}\nAbstract: {meta["abstract"]}',
        )
        for question in [str(q).strip() for q in (data or {}).get("questions", []) if str(q).strip()][: PER_TYPE["not_in_paper"]]:
            n += 1
            rows.append({
                "qid": f"{doc['key']}-{n:02d}", "doc": doc["key"], "split": "test" if doc["key"] in test else "dev", "type": "not_in_paper",
                "question": question, "answer": "(not in the paper)", "key_facts": "",
                "gold_page": "", "gold_section": "", "gold_sentence": "", "context": "",
                "generator_flags": "confirm_the_paper_does_not_answer_this",
            })
        print(f"  {n} candidates", flush=True)
    with REVIEW.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in COLUMNS})
    print(f"{len(rows)} candidates -> {REVIEW}; split: {split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
