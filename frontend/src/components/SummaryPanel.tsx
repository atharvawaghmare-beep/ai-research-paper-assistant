import { useEffect, useMemo, useRef, useState } from 'react';
import { useAuth } from '../context/AuthContext';
import { pageLabel, toMermaid } from '../lib/diagrams';
import {
  getEquationImageApi,
  getPaperSummaryApi,
  getSectionTranslationApi,
  listLanguagesApi,
  runSectionTranslationApi,
  type Diagram,
  type DiagramNode,
  type EquationExplanation,
  type PaperSectionTranslationResponse,
  type PaperSummaryResponse,
} from '../lib/paperTools';
import MermaidDiagram from './MermaidDiagram';
import ResearchBriefCard from './ResearchBriefCard';

// Generation is a multi-minute background task (many LLM calls per paper), not
// a quick status flip like paper processing — 8s keeps well under the
// endpoint's 30/minute rate limit even with other incidental calls in the
// same window, where 3s (fine for the fast paper-processing poll elsewhere)
// would exceed it and the UI would see 429s instead of progress.
const POLL_INTERVAL_MS = 8000;

function timeAgo(iso: string): string {
  const minutes = Math.round((Date.now() - new Date(iso).getTime()) / 60000);
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} hr ago`;
  const days = Math.round(hours / 24);
  return `${days} day${days === 1 ? '' : 's'} ago`;
}

function sectionAnchorId(index: number): string {
  return `summary-section-${index}`;
}

// What the background job is doing right now, from its step count — the job
// runs sections, then the overall summary, then one step per equation, then
// the methods list, then the three diagrams.
type DiagramKey = 'mind_map' | 'research_flow' | 'method_flow';
const DIAGRAM_TABS: { key: DiagramKey; label: string }[] = [
  { key: 'mind_map', label: 'Mind map' },
  { key: 'research_flow', label: 'Research flow' },
  { key: 'method_flow', label: 'Method flowchart' },
];

// Phase 24: "Translating... 2/4 (equation explanations)" — the summary
// translation fills in group by group, most-read parts first.
function translatingLabel(summary: PaperSummaryResponse): string {
  const progress = summary.translation_progress;
  if (!progress) return 'Translating...';
  return `Translating... ${progress.done}/${progress.total}${progress.label ? ` (${progress.label})` : ''}`;
}

function progressMessage(summary: PaperSummaryResponse): string {
  const progress = summary.progress;
  // Right after Regenerate the previous run's finished progress is still
  // stored until the new job writes its first step.
  if (!progress || progress.total === 0 || progress.done >= progress.total) return 'Starting...';
  // The backend says what it's doing; the step-count fallback below is for
  // summaries written before it did.
  if (progress.label) return progress.label;
  const sections = summary.outline.length;
  const equations = summary.equations.length;
  const done = progress.done;
  if (done < sections) return `Summarizing section ${done + 1} of ${sections}: ${summary.outline[done].heading}`;
  if (done === sections) return 'Writing the overall summary...';
  if (done < sections + 1 + equations) return `Explaining equation ${done - sections} of ${equations}...`;
  if (done === sections + 1 + equations) return 'Listing methods and datasets...';
  const diagram = DIAGRAM_TABS[done - sections - 2 - equations];
  return diagram ? `Drawing the ${diagram.label.toLowerCase()}...` : 'Finishing...';
}

// One diagram: Mermaid when the model's diagram validated, otherwise the plain
// ordered list the backend fell back to — every entry still links to its section.
function DiagramView({
  diagram,
  fileName,
  translatedTextClass,
  onNodeClick,
  onSectionClick,
}: {
  diagram: Diagram;
  fileName: string;
  translatedTextClass: string;
  onNodeClick: (node: DiagramNode) => void;
  onSectionClick: (index: number) => void;
}) {
  const source = useMemo(() => (diagram.nodes.length > 0 ? toMermaid(diagram) : null), [diagram]);

  return (
    <div className={`space-y-3 ${translatedTextClass}`}>
      {diagram.status === 'fallback' && diagram.error && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">{diagram.error}</div>
      )}
      {source ? (
        <MermaidDiagram
          code={source.code}
          nodesById={source.nodesById}
          onNodeClick={onNodeClick}
          fileName={fileName}
          title={DIAGRAM_TABS.find((tab) => tab.key === diagram.type)?.label ?? 'Diagram'}
        />
      ) : diagram.items.length > 0 ? (
        <ol data-testid="diagram-fallback-list" className="list-decimal space-y-2 pl-5 text-sm text-slate-700">
          {diagram.items.map((item, position) => (
            <li key={`${item.label}-${position}`}>
              {item.section_index !== null ? (
                <button
                  type="button"
                  onClick={() => onSectionClick(item.section_index as number)}
                  className="text-left hover:text-brand-700"
                >
                  {item.label} <span className="text-xs text-slate-400">({pageLabel(item.page_start, item.page_end)})</span>
                </button>
              ) : (
                item.label
              )}
            </li>
          ))}
        </ol>
      ) : (
        <p className="text-sm text-slate-500">Nothing to show for this diagram.</p>
      )}
    </div>
  );
}

// One key equation: a crop of the PDF itself (owner-only, fetched as a blob),
// so the equation never depends on the model — then the model's explanation,
// or a plain note when none could be written.
function EquationCard({
  paperId,
  equation,
  isGenerating,
  translatedTextClass,
  onSectionClick,
}: {
  paperId: string;
  equation: EquationExplanation;
  isGenerating: boolean;
  translatedTextClass: string;
  onSectionClick: (index: number) => void;
}) {
  const { token } = useAuth();
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageFailed, setImageFailed] = useState(false);

  useEffect(() => {
    if (!token || !equation.image_available) return;
    let url: string | null = null;
    let cancelled = false;
    getEquationImageApi(token, paperId, equation.number)
      .then((blob) => {
        if (cancelled) return;
        url = URL.createObjectURL(blob);
        setImageUrl(url);
      })
      .catch(() => !cancelled && setImageFailed(true));
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [token, paperId, equation.number, equation.image_available]);

  const parts = equation.explanation_parts;

  return (
    <article data-testid="equation-card" className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-sm font-semibold text-slate-900">Equation ({equation.number})</p>
        <button
          type="button"
          onClick={() => onSectionClick(equation.section_index)}
          className="text-xs font-medium text-brand-600 hover:text-brand-700"
        >
          {equation.section_title} · p. {equation.page}
        </button>
      </div>

      <div className="mt-3 overflow-x-auto rounded-lg border border-slate-100 bg-slate-50 p-3">
        {imageUrl ? (
          <img src={imageUrl} alt={`Equation ${equation.number}: ${equation.extracted_text}`} className="mx-auto max-w-full" />
        ) : (
          <p className="text-center text-xs text-slate-500">
            {imageFailed || !equation.image_available ? 'The equation image is not available.' : 'Loading equation image...'}
          </p>
        )}
      </div>

      <div className={`mt-3 space-y-2 text-sm leading-6 text-slate-700 ${translatedTextClass}`}>
        {parts ? (
          <>
            <p>
              <span className="font-medium text-slate-900">What it computes: </span>
              {parts.computes}
            </p>
            {parts.symbols.length > 0 && (
              <div>
                <p className="font-medium text-slate-900">Symbols</p>
                <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
                  {parts.symbols.map((item) => (
                    <div key={item.symbol} className="contents">
                      <dt className="font-mono text-xs leading-6 text-slate-900">{item.symbol}</dt>
                      <dd>{item.meaning}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            )}
            <p>
              <span className="font-medium text-slate-900">Why it matters: </span>
              {parts.why}
            </p>
          </>
        ) : equation.explanation_error ? (
          <p className="text-slate-500">{equation.explanation_error}</p>
        ) : isGenerating ? (
          <p className="text-slate-500">Explaining this equation...</p>
        ) : (
          <p className="text-slate-500">Explanation unavailable.</p>
        )}
      </div>
    </article>
  );
}

type SummaryPanelProps = {
  paperId: string;
  isPaperReady: boolean;
  lang: string | null;
  // Lets controls placed inside this panel (e.g. a "Translate" button right
  // on the overall summary) change the page's shared display language —
  // the same state the top-right LanguageSelector controls — rather than
  // introducing a second, independent translation path for one card.
  onLangChange: (lang: string | null) => void;
  // Phase 23 (optional): open the panel at a section — set by a chat answer's
  // "From the paper summary" citation. A new `nonce` repeats the jump.
  focusSection?: { index: number; nonce: number } | null;
};

export default function SummaryPanel({ paperId, isPaperReady, lang, onLangChange, focusSection = null }: SummaryPanelProps) {
  const { token } = useAuth();
  const [summary, setSummary] = useState<PaperSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [regenerating, setRegenerating] = useState(false);
  const [error, setError] = useState('');
  const [languages, setLanguages] = useState<Record<string, string>>({});

  useEffect(() => {
    if (!token) return;
    listLanguagesApi(token)
      .then(setLanguages)
      .catch(() => {
        // Leave empty — the overall-summary "Translate" button just won't render.
      });
  }, [token]);

  // Phase 18: "translate this section of the paper itself" — keyed by
  // outline index, independent of (and in addition to) the generated
  // summary's own translation above.
  const [sectionTranslations, setSectionTranslations] = useState<Record<number, PaperSectionTranslationResponse>>({});
  const [expandedSection, setExpandedSection] = useState<number | null>(null);

  // Contents links and equation cards jump to a section: scroll this panel
  // (not the window — the page around it shouldn't move), open the section
  // and highlight it briefly.
  // A diagram node jumps the same way, switching back to the summary view first.
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [highlighted, setHighlighted] = useState<number | null>(null);
  const highlightTimerRef = useRef<number | undefined>(undefined);
  const [view, setView] = useState<'summary' | 'diagrams'>('summary');
  const [diagramKey, setDiagramKey] = useState<DiagramKey>('mind_map');
  const [pendingJump, setPendingJump] = useState<number | null>(null);

  function jumpToSection(index: number) {
    setView('summary');
    setPendingJump(index);
  }

  // Runs once the summary view (and so the section card) is on screen.
  useEffect(() => {
    if (pendingJump === null || view !== 'summary') return;
    const index = pendingJump;
    setPendingJump(null);
    const container = scrollRef.current;
    const target = document.getElementById(sectionAnchorId(index)) as HTMLDetailsElement | null;
    if (!container || !target) return;
    target.open = true;
    container.scrollTo({ top: target.offsetTop - 12, behavior: 'smooth' });
    setHighlighted(index);
    // A newer jump restarts the 2 s highlight — otherwise an older timer for the
    // same section would clear the new highlight early.
    window.clearTimeout(highlightTimerRef.current);
    highlightTimerRef.current = window.setTimeout(() => setHighlighted(null), 2000);
  }, [pendingJump, view]);

  // Phase 23: a jump requested from outside (a chat citation), done once the
  // summary — and so the section card — has loaded.
  const handledFocusRef = useRef<number | null>(null);
  useEffect(() => {
    if (!focusSection || handledFocusRef.current === focusSection.nonce) return;
    if (!summary || summary.outline.length <= focusSection.index) return;
    handledFocusRef.current = focusSection.nonce;
    jumpToSection(focusSection.index);
  }, [focusSection, summary]);

  async function load(refresh = false) {
    if (!token || !isPaperReady) return;
    if (refresh) {
      setRegenerating(true);
    } else if (!summary) {
      setLoading(true);
    }
    setError('');

    try {
      const result = await getPaperSummaryApi(token, paperId, refresh, lang);
      setSummary(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load the summary');
    } finally {
      setLoading(false);
      setRegenerating(false);
    }
  }

  useEffect(() => {
    void load();
    // Re-fetch when the paper becomes ready, identity changes, or the
    // selected display language changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, paperId, isPaperReady, lang]);

  // Poll while generation is in progress, same pattern as paper-processing
  // status elsewhere in the app — this is a background task (many LLM calls
  // per paper), not a request the frontend waits on. Also polls while a
  // requested translation is still being generated.
  useEffect(() => {
    if (!token || !isPaperReady) return;
    const isGenerating = summary?.status === 'pending' || summary?.status === 'generating';
    const isTranslating = summary?.translation_status === 'pending' || summary?.translation_status === 'generating';
    if (!isGenerating && !isTranslating) return;

    const intervalId = window.setInterval(() => void load(), POLL_INTERVAL_MS);
    return () => window.clearInterval(intervalId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, paperId, isPaperReady, lang, summary?.status, summary?.translation_status]);

  async function translateSection(index: number) {
    if (!token || !lang) return;
    setExpandedSection(index);
    try {
      const result = await runSectionTranslationApi(token, paperId, index, lang);
      setSectionTranslations((current) => ({ ...current, [index]: result }));
    } catch (err) {
      setSectionTranslations((current) => ({
        ...current,
        [index]: {
          status: 'failed',
          cached: false,
          language: lang,
          section_index: index,
          heading: null,
          translated_heading: null,
          translated_text: null,
          page_start: null,
          page_end: null,
          generated_at: null,
          error: err instanceof Error ? err.message : 'Failed to translate this section',
        },
      }));
    }
  }

  // Poll any section translations still in progress.
  useEffect(() => {
    if (!token || !lang) return;
    const inProgress = Object.values(sectionTranslations).filter(
      (entry) => entry.status === 'pending' || entry.status === 'generating',
    );
    if (inProgress.length === 0) return;

    const intervalId = window.setInterval(() => {
      inProgress.forEach((entry) => {
        void getSectionTranslationApi(token, paperId, entry.section_index, lang).then((result) => {
          setSectionTranslations((current) => ({ ...current, [entry.section_index]: result }));
        });
      });
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(intervalId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, paperId, lang, sectionTranslations]);

  if (!isPaperReady) {
    return (
      <div className="grid h-full place-items-center px-5 text-center text-sm text-slate-500">
        The summary will be available once this paper finishes processing.
      </div>
    );
  }

  const isGenerating = summary?.status === 'pending' || summary?.status === 'generating';
  const isTranslated = Boolean(summary && summary.language !== 'en');
  const translatedTextClass = isTranslated ? 'translated-text' : '';

  return (
    <div ref={scrollRef} className="relative flex h-full flex-col gap-6 overflow-y-auto px-5 py-6">
      {loading && !summary ? (
        <div className="grid flex-1 place-items-center">
          <div className="flex items-center gap-2 text-sm text-slate-500">
            <span className="flex gap-1">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-brand-500" />
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-brand-500 [animation-delay:150ms]" />
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-brand-500 [animation-delay:300ms]" />
            </span>
            Loading...
          </div>
        </div>
      ) : error ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</div>
      ) : summary ? (
        <>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs font-medium uppercase tracking-[0.15em] text-slate-500">
              {summary.status === 'ready' && summary.cached && 'Cached summary'}
              {summary.status === 'ready' && !summary.cached && 'Freshly generated'}
              {summary.status === 'generating' && 'Generating...'}
              {summary.status === 'pending' && 'Queued...'}
              {summary.status === 'failed' && 'Generation failed'}
              {summary.generated_at && summary.status === 'ready' ? ` · ${timeAgo(summary.generated_at)}` : ''}
              {summary.translation_status === 'generating' && ` · ${translatingLabel(summary)}`}
              {summary.translation_status === 'failed' && ' · translation failed, showing English'}
            </p>
            <div className="flex items-center gap-2">
              {summary.status === 'ready' && (
                // Opens the printable layout (SummaryPrintPage) in a new tab; the
                // browser's print dialog saves it as a PDF, in the selected language.
                <a
                  href={`/papers/${paperId}/summary/print${lang ? `?lang=${encodeURIComponent(lang)}` : ''}`}
                  target="_blank"
                  rel="noopener"
                  data-testid="summary-download-pdf"
                  className="rounded-full border border-brand-200 bg-brand-50 px-3 py-1.5 text-xs font-medium text-brand-700 transition hover:bg-brand-100"
                >
                  Download PDF
                </a>
              )}
              <button
                type="button"
                onClick={() => void load(true)}
                disabled={regenerating || isGenerating}
                className="rounded-full border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
              >
                {regenerating ? 'Regenerating...' : summary.status === 'failed' ? 'Try again' : 'Regenerate'}
              </button>
            </div>
          </div>

          {summary.status === 'failed' && (
            <div
              data-testid="summary-error"
              className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700"
            >
              {(summary.error || 'Something went wrong generating the summary.').replace(/([^.!?])\s*$/, '$1.')}
              {(summary.section_summaries.some((section) => section.summary) || summary.equations.length > 0) &&
                ' What finished before the failure is shown below.'}
            </div>
          )}

          {isGenerating && (
            <div data-testid="summary-progress" className="rounded-xl border border-brand-100 bg-brand-50 px-4 py-3">
              <div className="flex items-center justify-between gap-3 text-sm text-brand-700">
                <span className="flex items-center gap-2">
                  <span className="flex gap-1">
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-brand-500" />
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-brand-500 [animation-delay:150ms]" />
                    <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-brand-500 [animation-delay:300ms]" />
                  </span>
                  {progressMessage(summary)}
                </span>
                {summary.progress && summary.progress.total > 0 && (
                  <span className="shrink-0 text-xs text-slate-500">
                    {summary.progress.done} / {summary.progress.total}
                  </span>
                )}
              </div>
              <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white">
                <div
                  className="h-full rounded-full bg-brand-500 transition-all"
                  style={{
                    width: `${summary.progress && summary.progress.total > 0 ? Math.round((summary.progress.done / summary.progress.total) * 100) : 0}%`,
                  }}
                />
              </div>
            </div>
          )}

          <div className="flex gap-2">
            {(['summary', 'diagrams'] as const).map((value) => (
              <button
                key={value}
                type="button"
                data-testid={`view-${value}`}
                onClick={() => setView(value)}
                className={[
                  'rounded-full px-3.5 py-1.5 text-xs font-medium transition',
                  view === value ? 'bg-slate-900 text-white' : 'border border-slate-200 bg-white text-slate-600 hover:bg-slate-50',
                ].join(' ')}
              >
                {value === 'summary' ? 'Contents & summaries' : 'Mind map & flowcharts'}
              </button>
            ))}
          </div>

          {view === 'diagrams' ? (
            <section className="space-y-4">
              <div className="flex flex-wrap gap-2">
                {DIAGRAM_TABS.map((tab) => (
                  <button
                    key={tab.key}
                    type="button"
                    onClick={() => setDiagramKey(tab.key)}
                    className={[
                      'rounded-full px-3 py-1 text-xs font-medium transition',
                      diagramKey === tab.key
                        ? 'bg-brand-600 text-white'
                        : 'border border-slate-200 bg-white text-slate-600 hover:bg-slate-50',
                    ].join(' ')}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
              {summary.visual_maps?.[diagramKey] ? (
                <DiagramView
                  key={`${diagramKey}-${summary.language}`}
                  diagram={summary.visual_maps[diagramKey] as Diagram}
                  fileName={`paper-${paperId}-${diagramKey.replace('_', '-')}`}
                  translatedTextClass={translatedTextClass}
                  onNodeClick={(node) => node.section_index !== null && jumpToSection(node.section_index)}
                  onSectionClick={jumpToSection}
                />
              ) : (
                <p className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-6 text-center text-sm text-slate-500">
                  {isGenerating
                    ? 'The diagrams are drawn last, after the summaries and equations.'
                    : 'No diagrams yet — regenerate the summary to draw them.'}
                </p>
              )}
            </section>
          ) : (
            <>
          {summary.research_brief ? (
            <ResearchBriefCard
              brief={summary.research_brief}
              translatedTextClass={translatedTextClass}
              onSectionClick={jumpToSection}
            />
          ) : (
            isGenerating && (
              <p className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-500">
                The research brief (headline results, contributions, limitations) is written after the section summaries.
              </p>
            )
          )}

          {summary.outline.length > 0 && (
            <section>
              <h3 className="mb-2 text-sm font-semibold text-slate-900">Contents</h3>
              <nav className="rounded-xl border border-slate-200 bg-white px-4 py-2">
                <ol className="divide-y divide-slate-100">
                  {summary.outline.map((section, index) => (
                    <li key={`${section.heading}-${index}`}>
                      <div className="flex items-center justify-between gap-3 py-2 text-sm text-slate-700">
                        <button
                          type="button"
                          data-testid="toc-link"
                          onClick={() => jumpToSection(index)}
                          className="min-w-0 flex-1 truncate text-left hover:text-brand-700"
                        >
                          {section.heading}
                        </button>
                        <span className="shrink-0 text-xs text-slate-400">
                          {pageLabel(section.page_start, section.page_end)}
                        </span>
                        {lang && (
                          <button
                            type="button"
                            onClick={() => void translateSection(index)}
                            className="shrink-0 rounded-full border border-slate-200 px-2 py-0.5 text-xs font-medium text-slate-500 transition hover:bg-slate-50"
                          >
                            Translate
                          </button>
                        )}
                      </div>

                      {expandedSection === index && sectionTranslations[index] && (
                        <div className="mb-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
                          {(sectionTranslations[index].status === 'pending' ||
                            sectionTranslations[index].status === 'generating') && (
                            <p className="text-slate-500">Translating this section...</p>
                          )}
                          {sectionTranslations[index].status === 'failed' && (
                            <p className="text-rose-600">{sectionTranslations[index].error || 'Translation failed.'}</p>
                          )}
                          {sectionTranslations[index].status === 'ready' && (
                            <div className="translated-text space-y-1 text-sm leading-6 text-slate-700">
                              <p className="font-medium text-slate-900">
                                {sectionTranslations[index].translated_heading}
                              </p>
                              <p className="whitespace-pre-wrap">{sectionTranslations[index].translated_text}</p>
                            </div>
                          )}
                        </div>
                      )}
                    </li>
                  ))}
                </ol>
              </nav>
            </section>
          )}

          {summary.outline.length > 0 && (
            <section className="space-y-2">
              <h3 className="text-sm font-semibold text-slate-900">Section summaries</h3>
              {/* One card per Contents entry from the start; each fills in as the
                  background job finishes it. */}
              {summary.outline.map((section, index) => {
                const entry = summary.section_summaries.find((item) => item.index === index);
                return (
                  <details
                    key={`${section.heading}-${index}`}
                    id={sectionAnchorId(index)}
                    data-testid="summary-section"
                    className={[
                      'group rounded-xl border px-4 py-3 transition',
                      highlighted === index ? 'border-brand-400 bg-brand-50 ring-2 ring-brand-100' : 'border-slate-200 bg-white',
                    ].join(' ')}
                  >
                    <summary className="flex cursor-pointer list-none items-center justify-between gap-3 text-sm font-medium text-slate-800">
                      <span className={`truncate ${translatedTextClass}`}>{entry?.heading ?? section.heading}</span>
                      <span className="flex shrink-0 items-center gap-2 text-xs font-normal text-slate-400">
                        {pageLabel(section.page_start, section.page_end)}
                        <span className="transition group-open:rotate-180">▾</span>
                      </span>
                    </summary>
                    <div className="mt-2 text-sm leading-6 text-slate-600">
                      {entry?.summary ? (
                        <>
                          {entry.summary_source === 'verbatim' && (
                            <span className="mb-1 block text-xs text-slate-400">Short section — shown as written</span>
                          )}
                          <p className={translatedTextClass}>{entry.summary}</p>
                          {entry.subsections && entry.subsections.length > 0 && (
                            <ul data-testid="subsection-summaries" className="mt-3 space-y-2 border-l-2 border-brand-100 pl-4">
                              {entry.subsections.map((sub) => (
                                <li key={`${sub.heading}-${sub.page_start}`}>
                                  <div className="flex flex-wrap items-baseline justify-between gap-x-3">
                                    <p className={`font-medium text-slate-800 ${translatedTextClass}`}>{sub.heading}</p>
                                    <span className="text-xs text-slate-400">{pageLabel(sub.page_start, sub.page_end)}</span>
                                  </div>
                                  <p className={`text-slate-600 ${translatedTextClass}`}>
                                    {sub.summary ?? "This subsection couldn't be summarized."}
                                  </p>
                                </li>
                              ))}
                            </ul>
                          )}
                        </>
                      ) : entry?.summary_source === 'failed' ? (
                        <p className="text-slate-400">This section couldn't be summarized.</p>
                      ) : isGenerating ? (
                        <p className="text-slate-400">Waiting to be summarized...</p>
                      ) : (
                        <p className="text-slate-400">No summary.</p>
                      )}
                    </div>
                  </details>
                );
              })}
            </section>
          )}

          {summary.overall_summary && (
            <section>
              <div className="mb-2 flex items-center justify-between gap-3">
                <h3 className="text-sm font-semibold text-slate-900">Overall summary</h3>
                {Object.keys(languages).length > 0 && (
                  <button
                    type="button"
                    onClick={() => onLangChange(lang ? null : Object.keys(languages)[0])}
                    className="shrink-0 rounded-full border border-slate-200 px-2.5 py-0.5 text-xs font-medium text-slate-500 transition hover:bg-slate-50"
                  >
                    {lang
                      ? 'Show in English'
                      : `Translate to ${languages[Object.keys(languages)[0]]}`}
                  </button>
                )}
              </div>
              {summary.translation_status === 'generating' && (
                <p data-testid="translation-progress" className="mb-2 text-xs text-slate-500">
                  {translatingLabel(summary)}
                </p>
              )}
              <div
                className={`whitespace-pre-wrap rounded-xl border border-slate-200 bg-slate-50 px-5 py-4 text-sm leading-6 text-slate-700 ${translatedTextClass}`}
              >
                {summary.overall_summary}
              </div>
            </section>
          )}

          {(summary.equations.length > 0 || summary.methods.length > 0) && (
            <section className="space-y-4">
              <h3 className="text-sm font-semibold text-slate-900">Equations & methods</h3>

              {summary.methods.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {summary.methods.map((method) => (
                    <span
                      key={method}
                      className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600"
                    >
                      {method}
                    </span>
                  ))}
                </div>
              )}

              {summary.equations.map((equation) => (
                <EquationCard
                  key={equation.number}
                  paperId={paperId}
                  equation={equation}
                  isGenerating={isGenerating}
                  translatedTextClass={translatedTextClass}
                  onSectionClick={jumpToSection}
                />
              ))}
            </section>
          )}
            </>
          )}
        </>
      ) : null}
    </div>
  );
}
