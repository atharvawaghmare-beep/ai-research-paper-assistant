import type { UploadedPaper } from './auth';
import type { Citation } from './chat';

export type SummaryStatus = 'pending' | 'generating' | 'ready' | 'failed';

export type OutlineSection = {
  index: number | null;
  heading: string;
  kind: 'front_matter' | 'section' | null;
  page_start: number;
  page_end: number;
  subsections: string[];
};

export type SectionSummary = {
  index: number | null; // position in `outline`
  heading: string;
  page_start: number;
  page_end: number;
  summary: string | null;
  // 'verbatim' = too short to summarize, shown as written; 'empty' = no
  // extractable text; 'failed' = the model call for this section failed.
  summary_source: 'llm' | 'verbatim' | 'empty' | 'failed' | null;
  char_count: number | null;
  // Per-subsection summaries, only for long sections with several subsections.
  subsections?: SubsectionSummary[];
};

export type SubsectionSummary = {
  heading: string;
  page_start: number;
  page_end: number;
  summary: string | null;
  summary_source: 'llm' | 'failed' | null;
};

// `label` says what the job is doing right now ("Summarizing section 3 of 8: Method").
export type SummaryProgress = { done: number; total: number; label?: string | null };

// Every item points at the section (and pages) it comes from; section_index
// null = the whole paper.
export type BriefSourceRef = { section_index: number | null; page_start: number; page_end: number };
export type BriefStatement = BriefSourceRef & { text: string };
export type BriefResult = BriefSourceRef & { value: string; description: string };
export type BriefLimitation = BriefStatement & { stated_by_authors: boolean };

export type ResearchBrief = {
  status: 'ok' | 'failed';
  tldr: string | null;
  problem: BriefStatement | null;
  gap: BriefStatement | null;
  method: BriefStatement | null;
  contributions: BriefStatement[];
  datasets: string[];
  metrics: string[];
  // Each value is verified to occur in the paper verbatim.
  key_results: BriefResult[];
  limitations: BriefLimitation[];
  dropped_results: number;
  error: string | null;
};

export type EquationSymbol = { symbol: string; meaning: string };

// A key numbered equation: shown as a crop of the PDF itself (fetched from
// /papers/{id}/equations/{number}/image), with the model's explanation next to
// it — or `explanation_error` when no explanation could be written.
export type EquationExplanation = {
  number: number;
  page: number;
  section_index: number;
  section_title: string;
  extracted_text: string;
  image_available: boolean;
  explanation: string | null;
  explanation_parts: { computes: string; symbols: EquationSymbol[]; why: string; dropped_symbols: number } | null;
  explanation_error: string | null;
};

export type TranslationStatus = 'pending' | 'generating' | 'ready' | 'failed';

export type PaperSummaryResponse = {
  status: SummaryStatus;
  cached: boolean;
  generated_at: string | null;
  progress: SummaryProgress | null;
  strategy: string | null;
  outline: OutlineSection[];
  section_summaries: SectionSummary[];
  overall_summary: string | null;
  equations: EquationExplanation[];
  equations_error: string | null;
  methods: string[];
  research_brief?: ResearchBrief | null;
  visual_maps: VisualMaps | null;
  error: string | null;
  language: string;
  translation_status: TranslationStatus | null;
  // Phase 24: while a summary translation runs — groups done / total and the
  // one in progress; the finished groups are already translated above.
  translation_progress?: { done: number; total: number; label: string | null } | null;
};

// Phase 20 diagrams — validated nodes/edges from the API; lib/diagrams.ts turns
// them into Mermaid. Every node carries the section and pages it comes from
// (section_index null = the whole paper).
export type DiagramNode = {
  id: string;
  label: string;
  kind: 'root' | 'branch' | 'leaf' | 'step';
  step: string | null;
  section_index: number | null;
  page_start: number;
  page_end: number;
};

export type DiagramEdge = { from: string; to: string; label: string | null };

export type DiagramListItem = { label: string; section_index: number | null; page_start: number; page_end: number };

export type Diagram = {
  type: 'mind_map' | 'research_flow' | 'method_flow';
  status: 'ok' | 'fallback';
  nodes: DiagramNode[];
  edges: DiagramEdge[];
  items: DiagramListItem[];
  error: string | null;
};

export type VisualMaps = {
  mind_map: Diagram | null;
  research_flow: Diagram | null;
  method_flow: Diagram | null;
};

export type FormatTemplateInfo = {
  id: string;
  name: string;
  description: string;
};

export type FormatReviewStatus = 'pending' | 'generating' | 'ready' | 'failed';

export type FormatChecklistItem = {
  id: string;
  name: string;
  required: boolean;
  present: boolean;
  heading: string | null;
  page_start: number | null;
  page_end: number | null;
};

export type FormatReviewFinding = {
  severity: 'missing' | 'issue' | 'suggestion';
  section: string;
  page: number | null;
  message: string;
  fix: string | null;
};

export type FormatReviewResponse = {
  status: FormatReviewStatus;
  cached: boolean;
  template_id: string;
  template_name: string;
  checklist: FormatChecklistItem[];
  findings: FormatReviewFinding[];
  generated_at: string | null;
  error: string | null;
  language: string;
  translation_status: TranslationStatus | null;
};

export type PaperSectionTranslationResponse = {
  status: TranslationStatus;
  cached: boolean;
  language: string;
  section_index: number;
  heading: string | null;
  translated_heading: string | null;
  translated_text: string | null;
  page_start: number | null;
  page_end: number | null;
  generated_at: string | null;
  error: string | null;
};

export type PaperCompareEntry = {
  paper: UploadedPaper;
  summary: string;
  cached: boolean;
  generated_at: string | null;
};

export type PaperCompareResponse = {
  papers: PaperCompareEntry[];
};

export type Difficulty = 'beginner' | 'intermediate' | 'expert';

export type ConceptExplanationResponse = {
  term: string;
  difficulty: Difficulty;
  explanation: string;
  citations: Citation[];
  language: string;
  // Set once saved to the paper's explanation history.
  id?: number | null;
  created_at?: string | null;
};

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1';

async function requestJson<T>(path: string, token: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBaseUrl}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${token}`,
      ...(options?.headers ?? {}),
    },
  });

  if (!response.ok) {
    const errorBody = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(errorBody?.detail ?? `Request failed with status ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export async function getPaperSummaryApi(
  token: string,
  paperId: number | string,
  refresh = false,
  lang: string | null = null,
): Promise<PaperSummaryResponse> {
  const query = new URLSearchParams({ ...(refresh ? { refresh: 'true' } : {}), ...(lang ? { lang } : {}) });
  const queryString = query.toString();
  return requestJson<PaperSummaryResponse>(`/papers/${paperId}/summary${queryString ? `?${queryString}` : ''}`, token);
}

// Equation images are owner-only, so they're fetched with the auth header and
// shown through an object URL rather than a plain <img src>.
export async function getEquationImageApi(token: string, paperId: number | string, number: number): Promise<Blob> {
  const response = await fetch(`${apiBaseUrl}/papers/${paperId}/equations/${number}/image`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!response.ok) {
    throw new Error(`Equation image unavailable (status ${response.status})`);
  }
  return response.blob();
}

export async function explainConceptApi(
  token: string,
  paperId: number | string,
  term: string,
  difficulty: Difficulty,
  lang: string | null = null,
): Promise<ConceptExplanationResponse> {
  return requestJson<ConceptExplanationResponse>(`/papers/${paperId}/explain`, token, {
    method: 'POST',
    body: JSON.stringify({ term, difficulty, ...(lang ? { lang } : {}) }),
  });
}

// Saved explanations for this paper, newest first.
export async function listExplanationsApi(token: string, paperId: number | string): Promise<ConceptExplanationResponse[]> {
  return requestJson<ConceptExplanationResponse[]>(`/papers/${paperId}/explanations`, token);
}

export async function listFormatTemplatesApi(token: string): Promise<FormatTemplateInfo[]> {
  return requestJson<FormatTemplateInfo[]>('/papers/format-templates', token);
}

export async function listLanguagesApi(token: string): Promise<Record<string, string>> {
  return requestJson<Record<string, string>>('/papers/languages', token);
}

export async function getFormatReviewApi(
  token: string,
  paperId: number | string,
  templateId: string,
  refresh = false,
  lang: string | null = null,
): Promise<FormatReviewResponse> {
  const query = new URLSearchParams({
    template: templateId,
    ...(refresh ? { refresh: 'true' } : {}),
    ...(lang ? { lang } : {}),
  });
  return requestJson<FormatReviewResponse>(`/papers/${paperId}/format-review?${query.toString()}`, token);
}

export async function runFormatReviewApi(
  token: string,
  paperId: number | string,
  templateId: string,
  lang: string | null = null,
): Promise<FormatReviewResponse> {
  const query = new URLSearchParams({ template: templateId, ...(lang ? { lang } : {}) });
  return requestJson<FormatReviewResponse>(`/papers/${paperId}/format-review?${query.toString()}`, token, {
    method: 'POST',
  });
}

export async function getSectionTranslationApi(
  token: string,
  paperId: number | string,
  sectionIndex: number,
  lang: string,
  refresh = false,
): Promise<PaperSectionTranslationResponse> {
  const query = new URLSearchParams({
    section_index: String(sectionIndex),
    lang,
    ...(refresh ? { refresh: 'true' } : {}),
  });
  return requestJson<PaperSectionTranslationResponse>(`/papers/${paperId}/translate-section?${query.toString()}`, token);
}

export async function runSectionTranslationApi(
  token: string,
  paperId: number | string,
  sectionIndex: number,
  lang: string,
): Promise<PaperSectionTranslationResponse> {
  const query = new URLSearchParams({ section_index: String(sectionIndex), lang });
  return requestJson<PaperSectionTranslationResponse>(`/papers/${paperId}/translate-section?${query.toString()}`, token, {
    method: 'POST',
  });
}

export async function comparePapersApi(token: string, paperIds: number[]): Promise<PaperCompareResponse> {
  const params = new URLSearchParams();
  paperIds.forEach((id) => params.append('paper_ids', String(id)));
  return requestJson<PaperCompareResponse>(`/papers/compare?${params.toString()}`, token);
}

// Saved comparisons (Compare page history).
export type SavedComparison = {
  id: number;
  papers: { id: number; title: string; processing_status: string }[];
  chat_session_id: number | null;
  question_count: number;
  created_at: string;
  updated_at: string;
};

export async function listComparisonsApi(token: string): Promise<SavedComparison[]> {
  return requestJson<SavedComparison[]>('/comparisons', token);
}

export async function saveComparisonApi(token: string, paperIds: number[]): Promise<SavedComparison> {
  return requestJson<SavedComparison>('/comparisons', token, {
    method: 'POST',
    body: JSON.stringify({ paper_ids: paperIds }),
  });
}

export async function setComparisonSessionApi(
  token: string,
  comparisonId: number,
  chatSessionId: number,
): Promise<SavedComparison> {
  return requestJson<SavedComparison>(`/comparisons/${comparisonId}`, token, {
    method: 'PATCH',
    body: JSON.stringify({ chat_session_id: chatSessionId }),
  });
}

export async function deleteComparisonApi(token: string, comparisonId: number): Promise<void> {
  await requestJson<{ deleted: boolean }>(`/comparisons/${comparisonId}`, token, { method: 'DELETE' });
}
