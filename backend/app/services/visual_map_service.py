from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable

# Diagrams for the structured summary (Phase 20): a mind map, a research-flow
# chart and a method flowchart, built from the finished section summaries. The
# LLM never writes drawing syntax — it answers in JSON, the code validates it
# (every node has a section and so a page reference, every edge joins existing
# nodes, no orphans, bounded size), retries once with the problems spelled out,
# and otherwise falls back to a plain ordered list. The frontend turns the
# validated nodes/edges into Mermaid; a broken diagram never reaches the UI.

logger = logging.getLogger("app.visual_maps")

MAX_FLOW_NODES = 12
MAX_POINTS_PER_BRANCH = 3
MAX_LABEL_WORDS = 12
MAX_FLOW_STEP_WORDS = 16  # research-flow boxes are wide; "at most 10" is asked for, 13-16 happens
MAX_POINT_WORDS = 12
METHOD_TEXT_CHARS = 9_000

RESEARCH_FLOW_STEPS = ("problem", "gap", "method", "experiments", "results", "conclusion")
RESEARCH_FLOW_TITLES = {
    "problem": "Problem",
    "gap": "Gap",
    "method": "Method",
    "experiments": "Experiments",
    "results": "Results",
    "conclusion": "Conclusion",
}

_METHOD_TITLE_RE = re.compile(
    r"method|approach|model|architecture|framework|training|algorithm|pipeline|system|design|"
    r"implementation|proposed|formulation|harness",
    re.IGNORECASE,
)
# Sections that are never "the method", even when one of their subsections
# matches (e.g. an Experiments section with a "Training details" subsection).
_NON_METHOD_TITLE_RE = re.compile(
    r"abstract|introduction|related|background|prior work|literature|experiment|result|evaluation|"
    r"benchmark|ablation|discussion|conclu|limitation|future|appendix",
    re.IGNORECASE,
)

MIND_MAP_PROMPT = (
    "You are given the numbered sections of a research paper with a summary of each. "
    "For each section, give 2-3 key points as short noun phrases (at most 8 words each), "
    "taken only from that section's summary — do not add anything it doesn't say. Reply "
    'with JSON: {"branches": [{"section": <section number>, "points": ["...", "..."]}]}'
)

RESEARCH_FLOW_PROMPT = (
    "You are given the numbered sections of a research paper with a summary of each, and "
    "possibly key facts checked against the paper. Describe the paper's research flow in "
    "six steps: problem (what it tackles), gap (what existing work lacks), method (what it "
    "proposes), experiments (how it is tested: data and setup), results (the paper's main "
    "finding, with its key number when one is given — not the motivating observation, "
    "which belongs to the problem), conclusion (the takeaway). For each step give a "
    "short label (at most 10 words) taken only from the given text, and the number of the "
    "section it comes from. If the paper doesn't state a step, use the label "
    '"Not stated" and section null. Reply with JSON: {"problem": {"label": "...", '
    '"section": <number>}, "gap": {...}, "method": {...}, "experiments": {...}, '
    '"results": {...}, "conclusion": {...}}'
)

METHOD_FLOW_PROMPT = (
    "You are given the method section(s) of a research paper. Draw the paper's own "
    "proposed pipeline, architecture or algorithm as a flowchart: 3-10 steps in the order "
    "the method runs (from its input to its output), each a short label (at most 8 words) "
    "naming a concrete component or operation described in the text, joined by edges "
    "showing what feeds into what. Do not include related work, motivation or "
    "experiments. Use only what the text describes. Every step must be connected to at "
    "least one other. Reply with JSON: "
    '{"nodes": [{"id": "n1", "label": "...", "section": <section number>}], '
    '"edges": [{"from": "n1", "to": "n2", "label": "optional short label"}]}'
)


class DiagramInvalid(ValueError):
    """The model's JSON doesn't describe a usable diagram."""


def _words(text: str) -> int:
    return len(text.split())


def _clean_label(value: object, max_words: int) -> str:
    label = " ".join(str(value or "").split()).strip(" .;:-")
    if not label:
        raise DiagramInvalid("a label is empty")
    if _words(label) > max_words:
        raise DiagramInvalid(f'label "{label[:60]}" is longer than {max_words} words')
    return label


def _section_number(value: object, sections: list[dict]) -> int:
    """Validate a 1-based section number from the model; return the 0-based index."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise DiagramInvalid(f"section {value!r} is not a number") from None
    if not 1 <= number <= len(sections):
        raise DiagramInvalid(f"section {number} doesn't exist (there are {len(sections)})")
    return number - 1


def _page_ref(section: dict) -> dict:
    return {
        "section_index": section["index"],
        "page_start": section["page_start"],
        "page_end": section["page_end"],
    }


def _numbered_summaries(sections: list[dict]) -> str:
    return "\n\n".join(
        f'{position + 1}. {section["title"]} (pages {section["page_start"]}-{section["page_end"]}): {section["summary"]}'
        for position, section in enumerate(sections)
    )


def _usable_sections(sections: list[dict]) -> list[dict]:
    return [s for s in sections if s.get("summary") and s.get("summary_source") != "empty"]


def _generate(
    call_llm: Callable[[list[dict[str, str]]], str],
    system_prompt: str,
    user_content: str,
    build: Callable[[dict], dict],
) -> tuple[dict | None, str | None]:
    """Ask for JSON, validate it with `build`; on failure retry once with the
    problem spelled out. Returns (diagram, None) or (None, last error)."""
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
    error: str | None = None
    for _ in range(2):
        raw = call_llm(messages)
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise DiagramInvalid("the reply is not a JSON object")
            return build(data), None
        except Exception as problem:
            # Anything the model's JSON trips in validation — including a shape
            # the checks didn't anticipate (a missing field reaching int(None))
            # — means "invalid diagram": retry, then fall back. A diagram must
            # never fail the whole structured summary.
            error = str(problem) if isinstance(problem, (ValueError, DiagramInvalid)) else f"unexpected reply shape ({problem})"
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That reply can't be used: {error}. Reply again with corrected JSON only."},
            ]
    return None, error


def build_mind_map(
    paper_title: str, page_count: int, sections: list[dict], call_llm: Callable[[list[dict[str, str]]], str]
) -> dict:
    """Root = paper, branches = detected sections (deterministic, so always
    correct), leaves = 2-3 key points per section from the LLM."""
    body = [s for s in _usable_sections(sections) if s["kind"] == "section"] or _usable_sections(sections)
    root = {"id": "root", "label": paper_title, "kind": "root", "section_index": None, "page_start": 1, "page_end": page_count}
    branches = [{"id": f"s{s['index']}", "label": s["title"], "kind": "branch", **_page_ref(s)} for s in body]
    base_edges = [{"from": "root", "to": branch["id"]} for branch in branches]

    def build(data: dict) -> dict:
        items = data.get("branches")
        if not isinstance(items, list) or not items:
            raise DiagramInvalid('"branches" must be a non-empty list')
        leaves: list[dict] = []
        edges = list(base_edges)
        for item in items:
            if not isinstance(item, dict):
                raise DiagramInvalid("each branch must be an object")
            position = _section_number(item.get("section"), body)
            points = item.get("points")
            if not isinstance(points, list) or not points:
                continue  # that branch just has no leaves
            for point_number, point in enumerate(points[:MAX_POINTS_PER_BRANCH]):
                leaf_id = f"s{body[position]['index']}p{point_number}"
                if any(leaf["id"] == leaf_id for leaf in leaves):
                    continue  # the same section listed twice: keep the first
                try:
                    label = _clean_label(point, MAX_POINT_WORDS)
                except DiagramInvalid:
                    continue  # one empty or overlong point is dropped, not the whole map
                leaves.append({"id": leaf_id, "label": label, "kind": "leaf", **_page_ref(body[position])})
                edges.append({"from": f"s{body[position]['index']}", "to": leaf_id})
        if not leaves:
            raise DiagramInvalid("no section has any key points")
        return {"nodes": [root, *branches, *leaves], "edges": edges}

    if len(body) < 2:
        return _fallback("mind_map", [b for b in branches], "fewer than two sections to map")
    diagram, error = _generate(call_llm, MIND_MAP_PROMPT, f'Paper: "{paper_title}"\n\nSections:\n\n{_numbered_summaries(body)}', build)
    if diagram is not None:
        return {"type": "mind_map", "status": "ok", **diagram, "items": [], "error": None}
    # The skeleton alone is still a correct, grounded mind map.
    logger.info("diagram_fallback type=mind_map reason=%s", error)
    return {
        "type": "mind_map",
        "status": "fallback",
        "nodes": [root, *branches],
        "edges": base_edges,
        "items": [],
        "error": "Key points for each section couldn't be generated reliably, so the mind map shows the sections only.",
    }


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "their", "they", "which", "using",
    "used", "paper", "approach", "method", "results", "result", "show", "shows", "based", "more", "than",
}


def _content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{4,}", text.lower()) if word not in _STOPWORDS}


def _best_matching_section(label: str, sections: list[dict]) -> int | None:
    """Position of the section sharing the most content words with `label`
    (title + summary), or None when no section shares any."""
    words = _content_words(label)
    scores = [len(words & _content_words(f'{s["title"]} {s.get("summary") or ""}')) for s in sections]
    best = max(range(len(sections)), key=lambda i: scores[i], default=None)
    return best if best is not None and scores[best] > 0 else None


def _brief_facts(brief: dict | None) -> str:
    """The research brief's checked facts, as extra input for the research flow."""
    if not brief or brief.get("status") != "ok":
        return ""
    lines = []
    for key in ("problem", "gap", "method"):
        if brief.get(key):
            lines.append(f"{key.capitalize()}: {brief[key]['text']}")
    lines += [f"Result: {r['value']} {r['description']}" for r in brief.get("key_results", [])]
    if brief.get("datasets"):
        lines.append(f"Datasets: {', '.join(brief['datasets'])}")
    return "\n\nKey facts checked against the paper:\n" + "\n".join(lines) if lines else ""


def _apply_brief(nodes: list[dict], brief: dict | None) -> list[dict]:
    """Where the research brief has a checked statement, it fills the step:
    problem, gap and method from the brief's one-sentence statements (the
    model's own short labels came out as cut-off fragments — "Increasing
    network depth leads"), results from the top headline result (its number is
    verified to occur in the paper), and an unstated conclusion from the main
    contribution. Experiments, and any step the brief lacks, keep the model's label."""
    if not brief or brief.get("status") != "ok":
        return nodes

    def step_from(text: str, ref: dict) -> dict:
        return {
            "label": _shorten(text, MAX_FLOW_STEP_WORDS),
            "section_index": ref["section_index"],
            "page_start": ref["page_start"],
            "page_end": ref["page_end"],
        }

    replacements: dict[str, dict] = {}
    for key in ("problem", "gap", "method"):
        statement = brief.get(key)
        if statement and statement.get("text"):
            replacements[key] = step_from(statement["text"], statement)
    if brief.get("key_results"):
        top = brief["key_results"][0]
        replacements["results"] = step_from(f"{top['value']} {top['description']}", top)
    if brief.get("contributions"):
        replacements["conclusion_if_unstated"] = step_from(brief["contributions"][0]["text"], brief["contributions"][0])
    if brief.get("datasets") and brief.get("key_results"):
        # The datasets are checked to be named in the paper; the step points
        # at where the headline result is reported.
        replacements["experiments_if_unstated"] = step_from(
            f"Evaluated on {', '.join(brief['datasets'][:4])}", brief["key_results"][0]
        )

    updated = []
    for node in nodes:
        unstated = node["label"].lower().rstrip(".") == "not stated"
        if node["id"] in replacements:
            node = {**node, **replacements[node["id"]]}
        elif unstated and f"{node['id']}_if_unstated" in replacements:
            node = {**node, **replacements[f"{node['id']}_if_unstated"]}
        updated.append(node)
    return updated


def _shorten(text: str, max_words: int) -> str:
    words = " ".join(text.split()).split()
    return " ".join(words) if len(words) <= max_words else " ".join(words[:max_words]).rstrip(",;:") + "…"


def build_research_flow(
    paper_title: str,
    page_count: int,
    sections: list[dict],
    call_llm: Callable[[list[dict[str, str]]], str],
    brief: dict | None = None,
) -> dict:
    usable = _usable_sections(sections)

    def build(data: dict) -> dict:
        nodes: list[dict] = []
        for step in RESEARCH_FLOW_STEPS:
            entry = data.get(step)
            if not isinstance(entry, dict):
                raise DiagramInvalid(f'step "{step}" is missing')
            label = _clean_label(entry.get("label"), MAX_FLOW_STEP_WORDS)
            whole_paper = {"section_index": None, "page_start": 1, "page_end": page_count}
            if label.lower().rstrip(".") == "not stated":
                # A step the paper doesn't state (common for slide decks) points
                # at the whole document, like a mind map's root, rather than at
                # an arbitrary "closest" section.
                ref = whole_paper
            else:
                try:
                    ref = _page_ref(usable[_section_number(entry.get("section"), usable)])
                except DiagramInvalid:
                    # The model often gives a real label with "section": null.
                    # The label came from the summaries, so the section whose
                    # title + summary share the most words with it is its source.
                    position = _best_matching_section(label, usable)
                    ref = _page_ref(usable[position]) if position is not None else whole_paper
            nodes.append({"id": step, "label": label, "kind": "step", "step": RESEARCH_FLOW_TITLES[step], **ref})

        edges = [{"from": a, "to": b} for a, b in zip(RESEARCH_FLOW_STEPS, RESEARCH_FLOW_STEPS[1:])]
        return {"nodes": nodes, "edges": edges}

    if not usable:
        return _fallback("research_flow", [], "no section summaries")
    diagram, error = _generate(
        call_llm,
        RESEARCH_FLOW_PROMPT,
        f'Paper: "{paper_title}"\n\nSections:\n\n{_numbered_summaries(usable)}{_brief_facts(brief)}',
        build,
    )
    if diagram is not None:
        return {"type": "research_flow", "status": "ok", "nodes": _apply_brief(diagram["nodes"], brief), "edges": diagram["edges"], "items": [], "error": None}
    return _fallback("research_flow", _section_items(usable), error)


def method_sections(sections: list[dict], preferred_index: int | None = None) -> list[dict]:
    """Sections describing the method: a method-like title ("Method",
    "Architecture"…) or — for titles like "3. Deep Residual Learning" — a
    method-like subsection ("3.3 Network Architectures"), never an
    introduction/related-work/experiments/conclusion section. Otherwise the
    section the research brief names as the method; otherwise the body sections
    that aren't one of those (slide decks, reports with unusual headings)."""
    usable = _usable_sections(sections)
    body = [s for s in usable if s["kind"] == "section"]
    chosen = [
        s
        for s in body
        if _METHOD_TITLE_RE.search(s["title"])
        or (not _NON_METHOD_TITLE_RE.search(s["title"]) and any(_METHOD_TITLE_RE.search(sub) for sub in s["subsections"]))
    ]
    if chosen:
        return chosen
    preferred = [s for s in body if s["index"] == preferred_index]
    if preferred:
        return preferred
    neutral = [s for s in body if not _NON_METHOD_TITLE_RE.search(s["title"])]
    return neutral or body[1:-1] or body


def _method_section_position(value: object, chosen: list[dict]) -> int:
    """Which of the listed method sections a node comes from. With one method
    section there's nothing to choose; otherwise the model sometimes numbers
    sections by their place in the whole paper ("section 3") instead of in the
    list it was given — accept that when it names exactly one listed section."""
    if len(chosen) == 1:
        return 0
    try:
        return _section_number(value, chosen)
    except DiagramInvalid as invalid:
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise invalid from None  # missing / non-numeric section
        matches = [position for position, section in enumerate(chosen) if section["index"] + 1 == number]
        if len(matches) == 1:
            return matches[0]
        raise invalid from None


def build_method_flow(
    paper_title: str,
    sections: list[dict],
    section_texts: dict[int, str],
    call_llm: Callable[[list[dict[str, str]]], str],
    preferred_index: int | None = None,
) -> dict:
    """The paper's own pipeline as nodes + edges. Best effort: on invalid JSON
    twice, an ordered list of the method sections' subsections/titles."""
    chosen = method_sections(sections, preferred_index)
    if not chosen:
        return _fallback("method_flow", [], "no method section found")

    per_section = max(1_000, METHOD_TEXT_CHARS // len(chosen))
    listed = "\n\n".join(
        f'Section {position + 1}: {section["title"]} (pages {section["page_start"]}-{section["page_end"]})\n'
        f'Summary: {section["summary"]}\nText: {section_texts.get(section["index"], "")[:per_section]}'
        for position, section in enumerate(chosen)
    )

    def build(data: dict) -> dict:
        raw_nodes = data.get("nodes")
        raw_edges = data.get("edges")
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise DiagramInvalid('"nodes" and "edges" must both be lists')
        if not 2 <= len(raw_nodes) <= MAX_FLOW_NODES:
            raise DiagramInvalid(f"there must be 2-{MAX_FLOW_NODES} nodes, not {len(raw_nodes)}")
        nodes: list[dict] = []
        ids: set[str] = set()
        for raw in raw_nodes:
            if not isinstance(raw, dict):
                raise DiagramInvalid("each node must be an object")
            node_id = str(raw.get("id") or "").strip()
            if not node_id or node_id in ids:
                raise DiagramInvalid(f"node id {node_id!r} is empty or repeated")
            ids.add(node_id)
            position = _method_section_position(raw.get("section"), chosen)
            nodes.append({"id": node_id, "label": _clean_label(raw.get("label"), MAX_LABEL_WORDS), "kind": "step", **_page_ref(chosen[position])})
        # Every node above is already validated (label + section/page ref), so
        # small slips in the edges are repaired rather than throwing the whole
        # flowchart away (ResNet: 7 good steps and one edge to a missing "n8"):
        # edges to missing nodes and self-loops are dropped; if no edge
        # survives, the steps — asked for "in the order the method runs" — are
        # chained in that order; steps still left unconnected are dropped.
        edges: list[dict] = []
        for raw in raw_edges:
            if not isinstance(raw, dict):
                continue
            source, target = str(raw.get("from") or "").strip(), str(raw.get("to") or "").strip()
            if source not in ids or target not in ids or source == target:
                continue
            if any(edge["from"] == source and edge["to"] == target for edge in edges):
                continue
            label = " ".join(str(raw.get("label") or "").split())
            edges.append({"from": source, "to": target, **({"label": label[:40]} if label else {})})
        connected = {edge["from"] for edge in edges} | {edge["to"] for edge in edges}
        if len(connected) < max(3, (len(nodes) + 1) // 2):
            # Most steps lost their edges: keep every step, in the order given,
            # rather than a two-box "Input -> Prediction" remnant (DenseNet).
            edges = [{"from": a["id"], "to": b["id"]} for a, b in zip(nodes, nodes[1:])]
        else:
            nodes = [node for node in nodes if node["id"] in connected]
        if len(nodes) < 3:
            raise DiagramInvalid("fewer than three connected steps")
        return {"nodes": nodes, "edges": edges}

    diagram, error = _generate(call_llm, METHOD_FLOW_PROMPT, f'Paper: "{paper_title}"\n\n{listed}', build)
    if diagram is not None:
        return {"type": "method_flow", "status": "ok", **diagram, "items": [], "error": None}
    items = [
        {"label": name, **_page_ref(section)} for section in chosen for name in (section["subsections"] or [section["title"]])
    ]
    return _fallback("method_flow", items, error)


def _section_items(sections: list[dict]) -> list[dict]:
    return [{"label": s["title"], **_page_ref(s)} for s in sections]


_FALLBACK_MESSAGES = {
    "research_flow": "A research-flow chart couldn't be drawn reliably for this paper, so its sections are listed in order instead.",
    "method_flow": "A flowchart of the method couldn't be drawn reliably for this paper, so its steps are listed in order instead.",
    "mind_map": "A mind map couldn't be drawn for this paper, so its sections are listed in order instead.",
}


def _fallback(kind: str, items: list[dict], error: str | None) -> dict:
    """Plain ordered list instead of a diagram — every item still carries its
    section and pages. The validator's reason goes to the log; the user gets a
    plain sentence."""
    if error:
        logger.info("diagram_fallback type=%s reason=%s", kind, error)
    return {
        "type": kind,
        "status": "fallback",
        "nodes": [],
        "edges": [],
        "items": [{"label": item["label"], **{k: item[k] for k in ("section_index", "page_start", "page_end")}} for item in items],
        "error": _FALLBACK_MESSAGES[kind] if error else None,
    }
