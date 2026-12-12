from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class UploadedPaperRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    user_id: int
    title: str
    original_filename: str
    storage_path: str
    mime_type: str | None
    file_size_bytes: int | None
    checksum_sha256: str | None
    processing_status: str
    page_count: int | None
    paper_metadata: dict | None
    uploaded_at: datetime
    processed_at: datetime | None
    summary_generated_at: datetime | None
    last_viewed_at: datetime | None
    is_user_authored: bool


class ExtractedPage(BaseModel):
    page_number: int
    text: str


class ExtractedDocumentMetadata(BaseModel):
    paper_id: int
    title: str
    original_filename: str
    storage_path: str
    file_size_bytes: int | None
    total_pages: int
    pdf_metadata: dict


class ExtractedPdfResponse(BaseModel):
    metadata: ExtractedDocumentMetadata
    pages: list[ExtractedPage]


class OutlineSectionSchema(BaseModel):
    index: int | None = None
    heading: str
    kind: Literal["front_matter", "section"] | None = None
    page_start: int
    page_end: int
    subsections: list[str] = Field(default_factory=list)


class SubsectionSummarySchema(BaseModel):
    heading: str
    page_start: int
    page_end: int
    summary: str | None = None
    summary_source: Literal["llm", "failed"] | None = None


class SectionSummarySchema(BaseModel):
    index: int | None = Field(default=None, description="Position of this section in `outline`.")
    heading: str
    page_start: int
    page_end: int
    summary: str | None = None
    summary_source: Literal["llm", "verbatim", "empty", "failed"] | None = Field(
        default=None,
        description="'verbatim' = the section is too short to summarize, so its text is shown as written; "
        "'empty' = no extractable text; 'failed' = the model call for this section failed.",
    )
    char_count: int | None = None
    subsections: list[SubsectionSummarySchema] = Field(
        default_factory=list, description="Per-subsection summaries, only for long sections with several subsections."
    )


class SummaryProgress(BaseModel):
    done: int = 0
    total: int = 0
    label: str | None = Field(default=None, description="What the job is doing right now, e.g. 'Summarizing section 3 of 8: Method'.")


class BriefSourceRef(BaseModel):
    section_index: int | None = Field(description="Position in `outline` of the section this comes from; None = the whole paper.")
    page_start: int
    page_end: int


class BriefStatement(BriefSourceRef):
    text: str


class BriefResult(BriefSourceRef):
    value: str = Field(description="The number exactly as written in the paper (verified to occur in it).")
    description: str


class BriefLimitation(BriefStatement):
    stated_by_authors: bool = Field(
        description="True when the paper itself raises this limitation; False = inferred by the model from the paper."
    )


class ResearchBrief(BaseModel):
    status: Literal["ok", "failed"]
    tldr: str | None = None
    problem: BriefStatement | None = None
    gap: BriefStatement | None = None
    method: BriefStatement | None = None
    contributions: list[BriefStatement] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list, description="Only names that occur in the paper.")
    metrics: list[str] = Field(default_factory=list, description="Only names that occur in the paper.")
    key_results: list[BriefResult] = Field(default_factory=list)
    limitations: list[BriefLimitation] = Field(default_factory=list)
    dropped_results: int = Field(default=0, description="Results the model gave whose number isn't in the paper (discarded).")
    error: str | None = None


class EquationSymbol(BaseModel):
    symbol: str
    meaning: str


class EquationExplanationParts(BaseModel):
    computes: str
    symbols: list[EquationSymbol] = Field(
        default_factory=list, description="Only symbols verified to occur in the equation's extracted text."
    )
    why: str
    dropped_symbols: int = Field(default=0, description="Symbols the model listed that aren't in this equation (discarded).")


class EquationExplanationSchema(BaseModel):
    number: int = Field(description="The equation's own number in the paper, e.g. 3 for '(3)'.")
    page: int
    section_index: int = Field(description="Position in `outline` of the section the equation is in.")
    section_title: str
    extracted_text: str = Field(
        description="The equation as extracted from the PDF — often garbled; the image "
        "(GET /papers/{id}/equations/{number}/image) is the faithful version."
    )
    image_available: bool
    explanation: str | None = None
    explanation_parts: EquationExplanationParts | None = None
    explanation_error: str | None = Field(
        default=None, description="Set when no explanation could be written (model unreachable or unusable reply); the image still shows."
    )


class DiagramNode(BaseModel):
    id: str
    label: str
    kind: Literal["root", "branch", "leaf", "step"]
    step: str | None = Field(default=None, description="Research-flow step name (Problem, Gap, ...).")
    section_index: int | None = Field(
        description="The section this node comes from; None for a mind map's root or a research-flow step the paper doesn't state (the whole paper)."
    )
    page_start: int
    page_end: int


class DiagramEdge(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    source: str = Field(alias="from")
    target: str = Field(alias="to")
    label: str | None = None


class DiagramListItem(BaseModel):
    label: str
    section_index: int | None
    page_start: int
    page_end: int


class Diagram(BaseModel):
    type: Literal["mind_map", "research_flow", "method_flow"]
    status: Literal["ok", "fallback"] = Field(
        description="'fallback' = the model's diagram didn't validate twice; `items` holds a plain ordered list instead "
        "(for a mind map: the section skeleton without key points)."
    )
    nodes: list[DiagramNode] = Field(default_factory=list)
    edges: list[DiagramEdge] = Field(default_factory=list)
    items: list[DiagramListItem] = Field(default_factory=list)
    error: str | None = None


class VisualMaps(BaseModel):
    mind_map: Diagram | None = None
    research_flow: Diagram | None = None
    method_flow: Diagram | None = None


class SummaryTranslationProgress(BaseModel):
    done: int
    total: int
    label: str | None = None


class PaperSummaryResponse(BaseModel):
    status: Literal["pending", "generating", "ready", "failed"]
    cached: bool
    generated_at: datetime | None
    progress: SummaryProgress | None = Field(
        default=None, description="Steps done / total for the current or last generation (sections, overview, equations, methods, diagrams)."
    )
    strategy: str | None = Field(default=None, description="How the sections were detected (outline, numbered_headings, ...).")
    outline: list[OutlineSectionSchema] = Field(default_factory=list)
    section_summaries: list[SectionSummarySchema] = Field(default_factory=list)
    overall_summary: str | None = None
    equations: list[EquationExplanationSchema] = Field(default_factory=list)
    equations_error: str | None = None
    methods: list[str] = Field(default_factory=list)
    research_brief: ResearchBrief | None = Field(
        default=None, description="TL;DR, problem, method, contributions, headline results and limitations, each with its source pages."
    )
    visual_maps: VisualMaps | None = Field(
        default=None, description="Mind map, research flow and method flowchart (Phase 20); drawn last, None until then."
    )
    error: str | None = None
    # Phase 18: "language" is what's actually shown in the fields above right
    # now — "en" until a requested translation is actually ready, at which
    # point it flips to the target language. `translation_status` is None
    # when no ?lang= was requested at all; otherwise it's the background
    # translation job's own status, polled the same way summary_status is.
    language: str = "en"
    translation_status: Literal["pending", "generating", "ready", "failed"] | None = None
    # Phase 24: while a summary translation runs, which groups are done
    # ({done, total, label of the group in progress}); the finished groups are
    # already shown translated in the fields above.
    translation_progress: SummaryTranslationProgress | None = None


class ConceptExplanationRequest(BaseModel):
    term: str = Field(min_length=1, max_length=200)
    difficulty: Literal["beginner", "intermediate", "expert"] = "intermediate"
    lang: str | None = None


class ConceptExplanationResponse(BaseModel):
    term: str
    difficulty: Literal["beginner", "intermediate", "expert"]
    explanation: str
    citations: list[dict]
    language: str = "en"
    # Set when the explanation was saved to the paper's history (always, since
    # explanations are now kept); optional so the shape stays backward-compatible.
    id: int | None = None
    created_at: datetime | None = None


class CategoryScore(BaseModel):
    category: str
    name: str
    probability: float = Field(description="Calibrated probability (0-1) from the category classifier.")


class CategoryPredictions(BaseModel):
    """The classifier's view of a paper, shown the same way on every page:
    primary category (softmax over the 9) + also-relevant categories (each
    above its own tuned threshold), with calibrated percentages."""

    available: bool = True
    calibrated: bool = True
    primary: CategoryScore | None = None
    also_relevant: list[CategoryScore] = Field(default_factory=list)


class ExternalPaperResult(BaseModel):
    source: Literal["arxiv", "semantic_scholar"]
    external_id: str
    title: str
    authors: list[str]
    abstract: str | None
    year: int | None
    pdf_url: str | None
    external_url: str | None
    importable: bool = Field(
        description="False when the provider has no downloadable PDF for this result "
        "(e.g. a Semantic Scholar paper with no open-access copy) — the frontend should "
        "disable import rather than let it fail server-side."
    )
    citation_count: int | None = Field(
        default=None,
        description="How many papers cite this one, when known. Only populated for "
        "citation-graph entries (references/citing papers/related suggestions) — "
        "plain arXiv/Semantic Scholar search results don't carry this.",
    )
    recommendation_score: float | None = None
    matched_categories: list[str] = Field(default_factory=list)
    predicted_categories: CategoryPredictions | None = Field(
        default=None,
        description="The category classifier's primary + also-relevant categories for this "
        "paper (from its title and abstract); set on recommendations and search results.",
    )
    categories: list[str] = Field(
        default_factory=list,
        description="Topic labels for this result: real arXiv category codes "
        "(e.g. 'cs.LG') for arXiv results, or Semantic Scholar's own "
        "field-of-study strings for Semantic Scholar results — display-only "
        "badges, not a taxonomy unified across both sources.",
    )


class PaperSearchResponse(BaseModel):
    query: str
    results: list[ExternalPaperResult]
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal problems (e.g. one provider timed out) — results may be partial.",
    )


class PaperRecommendationResponse(BaseModel):
    recommendations: list[ExternalPaperResult]
    interest_profile: dict[str, float]
    warnings: list[str] = Field(default_factory=list)
    message: str | None = None
    library_changed: bool | None = Field(
        default=None,
        description="True when the library's category composition differs from the one last shown "
        "(papers adding or removing categories were inserted/deleted); the set is then rebuilt.",
    )
    generated_at: datetime | None = Field(default=None, description="When this recommendation set was computed.")
    note: str | None = Field(default=None, description="Why the set did or didn't change (shown next to Refresh).")


class PaperImportRequest(BaseModel):
    source: Literal["arxiv", "semantic_scholar"]
    external_id: str = Field(min_length=1, max_length=200)
    pdf_url: str = Field(min_length=1, max_length=2048)
    title: str | None = Field(default=None, max_length=255)
    external_url: str | None = Field(default=None, max_length=2048)
    categories: list[str] = Field(default_factory=list, max_length=20)


class PaperCitationsResponse(BaseModel):
    paper_id: int
    available: bool = Field(
        description="False when this paper has no external identity to look up (a "
        "manual upload) or Semantic Scholar has no record for it — a legitimate "
        "outcome the frontend should show as 'not available', not an error."
    )
    citation_count: int | None
    reference_count: int | None
    references: list[ExternalPaperResult]
    citing_papers: list[ExternalPaperResult]
    related_papers: list[ExternalPaperResult] = Field(
        description="A small, explainable subset of references + citing papers, "
        "ranked importable-first then by citation count — a simple heuristic, not "
        "a real recommender."
    )
    fetched_at: datetime | None
    message: str | None = None


class FormatTemplateInfo(BaseModel):
    id: str
    name: str
    description: str


class FormatChecklistItem(BaseModel):
    id: str
    name: str
    required: bool
    present: bool
    heading: str | None = None
    page_start: int | None = None
    page_end: int | None = None


class FormatReviewFinding(BaseModel):
    severity: Literal["missing", "issue", "suggestion"]
    section: str
    page: int | None = None
    message: str
    fix: str | None = None


class FormatReviewResponse(BaseModel):
    status: Literal["pending", "generating", "ready", "failed"]
    cached: bool
    template_id: str
    template_name: str
    checklist: list[FormatChecklistItem] = Field(default_factory=list)
    findings: list[FormatReviewFinding] = Field(default_factory=list)
    generated_at: datetime | None = None
    error: str | None = None
    # Phase 18 — same meaning as on PaperSummaryResponse: "language" is what's
    # actually shown in `findings` right now; `translation_status` is None
    # unless a `lang` was requested for this call.
    language: str = "en"
    translation_status: Literal["pending", "generating", "ready", "failed"] | None = None


class PaperSectionTranslationResponse(BaseModel):
    status: Literal["pending", "generating", "ready", "failed"]
    cached: bool
    language: str
    section_index: int
    heading: str | None = None
    translated_heading: str | None = None
    translated_text: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    generated_at: datetime | None = None
    error: str | None = None


class PaperCompareEntry(BaseModel):
    paper: UploadedPaperRead
    summary: str
    cached: bool
    generated_at: datetime | None


class PaperCompareResponse(BaseModel):
    papers: list[PaperCompareEntry]
