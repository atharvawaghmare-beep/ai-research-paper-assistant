import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams, useSearchParams } from 'react-router-dom';
import { renderMermaidSvg } from '../components/MermaidDiagram';
import { useAuth } from '../context/AuthContext';
import { getPaperApi, type UploadedPaper } from '../lib/auth';
import { pageLabel, toMermaid } from '../lib/diagrams';
import {
  getEquationImageApi,
  getPaperSummaryApi,
  type BriefSourceRef,
  type BriefStatement,
  type Diagram,
  type PaperSummaryResponse,
} from '../lib/paperTools';

// Printable summary ("Download PDF" on the summary panel). The page lays the
// finished structured summary out for A4 — research brief, overview, contents,
// section summaries, key equations (the real PDF crops), methods and the three
// diagrams — and the browser's own print dialog saves it as a PDF. Rendering in
// the browser keeps Devanagari (Hindi) text, the diagrams and the equation
// images exactly as they look in the app; no server-side PDF library is needed.

type DiagramKey = 'mind_map' | 'research_flow' | 'method_flow';
const DIAGRAMS: { key: DiagramKey; label: string }[] = [
  { key: 'mind_map', label: 'Mind map' },
  { key: 'research_flow', label: 'Research flow' },
  { key: 'method_flow', label: 'Method flowchart' },
];
const LANGUAGE_NAMES: Record<string, string> = { en: 'English', hi: 'Hindi' };

const PRINT_CSS = `
@page {
  size: A4;
  margin: 16mm 15mm 18mm;
  @bottom-left { content: "Marginal · AI Research Paper Assistant"; font: 8pt Inter, sans-serif; color: #94a3b8; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 8pt Inter, sans-serif; color: #94a3b8; }
}
@media print {
  html, body { background: #ffffff !important; }
  .sp-no-print { display: none !important; }
  .sp-sheet { box-shadow: none !important; margin: 0 !important; padding: 0 !important; max-width: none !important; border: 0 !important; }
  .sp-root { background: #ffffff !important; padding: 0 !important; }
  .sp-doc { font-size: 10.5pt; }
}
.sp-doc { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.sp-avoid { break-inside: avoid; page-break-inside: avoid; }
.sp-doc h2, .sp-doc h3 { break-after: avoid; page-break-after: avoid; }
.sp-diagram { break-inside: avoid; page-break-inside: avoid; }
.sp-diagram-first { break-before: page; page-break-before: always; }
.sp-diagram svg { display: block; width: 100%; height: auto; max-height: 232mm; margin: 0 auto; }
.sp-diagram-compact svg { max-height: 150mm; }
`;

function SourceRef({ source }: { source: BriefSourceRef }) {
  return (
    <span className="whitespace-nowrap text-[0.8em] font-medium text-slate-400">
      {source.section_index === null ? 'whole paper' : pageLabel(source.page_start, source.page_end)}
    </span>
  );
}

function SectionTitle({ children, note }: { children: string; note?: string }) {
  return (
    <div className="mb-3 mt-8 flex items-baseline justify-between gap-3 border-b border-slate-200 pb-1.5">
      <h2 className="text-[1.25em] font-semibold tracking-tight text-slate-900">{children}</h2>
      {note && <span className="text-[0.75em] text-slate-400">{note}</span>}
    </div>
  );
}

function Statement({ label, statement }: { label: string; statement: BriefStatement | null }) {
  if (!statement) return null;
  return (
    <div className="sp-avoid rounded-lg border border-slate-200 p-3">
      <div className="flex items-baseline justify-between gap-2">
        <p className="text-[0.72em] font-semibold uppercase tracking-[0.12em] text-slate-500">{label}</p>
        <SourceRef source={statement} />
      </div>
      <p className="mt-1 leading-relaxed text-slate-800">{statement.text}</p>
    </div>
  );
}

// Mermaid's SVG carries a fixed max-width; the print layout sizes it to the
// page instead (full width, at most one page tall, aspect ratio kept).
function fitSvg(markup: string): string {
  const doc = new DOMParser().parseFromString(markup, 'image/svg+xml');
  const svg = doc.documentElement;
  svg.removeAttribute('height');
  svg.setAttribute('width', '100%');
  svg.removeAttribute('style');
  return new XMLSerializer().serializeToString(svg);
}

export default function SummaryPrintPage() {
  const { paperId } = useParams();
  const [searchParams] = useSearchParams();
  const lang = searchParams.get('lang') || null;
  const { token } = useAuth();
  const [paper, setPaper] = useState<UploadedPaper | null>(null);
  const [summary, setSummary] = useState<PaperSummaryResponse | null>(null);
  const [error, setError] = useState('');
  const [images, setImages] = useState<Record<number, string>>({});
  const [diagramSvgs, setDiagramSvgs] = useState<Partial<Record<DiagramKey, string>>>({});
  const printedRef = useRef(false);

  const translating = summary?.translation_status === 'pending' || summary?.translation_status === 'generating';

  useEffect(() => {
    if (!token || !paperId) return;
    let cancelled = false;
    Promise.all([getPaperApi(token, paperId), getPaperSummaryApi(token, paperId, false, lang)])
      .then(([paperResult, summaryResult]) => {
        if (cancelled) return;
        setPaper(paperResult);
        setSummary(summaryResult);
      })
      .catch((err) => !cancelled && setError(err instanceof Error ? err.message : 'Could not load the summary.'));
    return () => {
      cancelled = true;
    };
  }, [token, paperId, lang]);

  // A Hindi summary may still be translating — wait for it (same 8 s poll as the panel).
  useEffect(() => {
    if (!token || !paperId || !translating) return;
    const id = window.setInterval(() => {
      void getPaperSummaryApi(token, paperId, false, lang).then(setSummary).catch(() => undefined);
    }, 8000);
    return () => window.clearInterval(id);
  }, [token, paperId, lang, translating]);

  // Equation images (owner-only, fetched with the token); a failed one is marked "".
  useEffect(() => {
    if (!token || !paperId || !summary) return;
    const urls: string[] = [];
    let cancelled = false;
    summary.equations.forEach((equation) => {
      if (!equation.image_available) {
        setImages((current) => ({ ...current, [equation.number]: '' }));
        return;
      }
      getEquationImageApi(token, paperId, equation.number)
        .then((blob) => {
          const url = URL.createObjectURL(blob);
          urls.push(url);
          if (!cancelled) setImages((current) => ({ ...current, [equation.number]: url }));
        })
        .catch(() => !cancelled && setImages((current) => ({ ...current, [equation.number]: '' })));
    });
    return () => {
      cancelled = true;
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
    // Only once per loaded summary, not on every translation poll.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, paperId, summary?.generated_at]);

  // Diagrams, drawn one after another (Mermaid renders one at a time).
  const visualMaps = summary?.visual_maps;
  useEffect(() => {
    if (!visualMaps || translating) return;
    let cancelled = false;
    void (async () => {
      for (const { key } of DIAGRAMS) {
        const diagram = visualMaps[key];
        if (!diagram || diagram.nodes.length === 0) {
          if (!cancelled) setDiagramSvgs((current) => ({ ...current, [key]: '' }));
          continue;
        }
        try {
          let code = toMermaid(diagram).code;
          // On a portrait page the left-to-right research flow is a thin strip
          // with tiny text; top-to-bottom reads well.
          if (key === 'research_flow') code = code.replace(/^flowchart LR/, 'flowchart TD');
          const svg = fitSvg(await renderMermaidSvg(code));
          if (!cancelled) setDiagramSvgs((current) => ({ ...current, [key]: svg }));
        } catch {
          if (!cancelled) setDiagramSvgs((current) => ({ ...current, [key]: '' }));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [visualMaps, translating]);

  const ready = useMemo(() => {
    if (!summary || summary.status !== 'ready' || translating) return false;
    const imagesDone = summary.equations.every((equation) => equation.number in images);
    const diagramsDone = !summary.visual_maps || DIAGRAMS.every(({ key }) => key in diagramSvgs);
    return imagesDone && diagramsDone;
  }, [summary, translating, images, diagramSvgs]);

  // Once everything is drawn: name the file after the paper and open the print
  // dialog (once); "Save as PDF" stays available in the toolbar.
  useEffect(() => {
    if (!ready || !paper) return;
    const previousTitle = document.title;
    document.title = `${paper.title} — Summary${summary && summary.language !== 'en' ? ` (${LANGUAGE_NAMES[summary.language] ?? summary.language})` : ''}`;
    if (!printedRef.current) {
      printedRef.current = true;
      void document.fonts.ready.then(() => window.setTimeout(() => window.print(), 300));
    }
    return () => {
      document.title = previousTitle;
    };
  }, [ready, paper, summary]);

  const brief = summary?.research_brief?.status === 'ok' ? summary.research_brief : null;
  const isTranslated = Boolean(summary && summary.language !== 'en');
  const authors = paper?.paper_metadata && Array.isArray(paper.paper_metadata.authors) ? (paper.paper_metadata.authors as string[]) : [];

  return (
    <div className="sp-root min-h-screen bg-slate-100 px-4 py-6">
      <style>{PRINT_CSS}</style>

      <div className="sp-no-print mx-auto mb-4 flex max-w-[210mm] flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
        <div className="text-sm text-slate-600">
          <Link to={`/papers/${paperId}`} className="font-medium text-brand-600 hover:text-brand-700">
            ← Back to the paper
          </Link>
          <span className="mx-2 text-slate-300">|</span>
          {error
            ? 'Could not load the summary.'
            : !summary
              ? 'Loading the summary...'
              : summary.status !== 'ready'
                ? 'The summary is still being generated — open this again when it is ready.'
                : translating
                  ? `Waiting for the ${LANGUAGE_NAMES[lang ?? ''] ?? ''} translation to finish...`
                  : ready
                    ? 'Ready. In the print window choose "Save as PDF" as the destination.'
                    : 'Preparing equations and diagrams...'}
        </div>
        <button
          type="button"
          onClick={() => window.print()}
          disabled={!ready}
          className="rounded-full bg-brand-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          Save as PDF
        </button>
        <p className="w-full text-xs text-slate-400">
          Tip: in the print window, open "More settings" and untick "Headers and footers" for a clean page.
        </p>
      </div>

      {error && (
        <div className="sp-no-print mx-auto max-w-[210mm] rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">{error}</div>
      )}

      {summary && paper && summary.status === 'ready' && (
        <article
          data-testid="summary-print"
          className={`sp-sheet sp-doc mx-auto max-w-[210mm] bg-white px-[15mm] py-[14mm] text-[14px] text-slate-800 shadow-lg ${isTranslated ? 'translated-text' : ''}`}
        >
          {/* Title block */}
          <header className="border-b-2 border-brand-600 pb-4">
            <p className="text-[0.72em] font-semibold uppercase tracking-[0.18em] text-brand-600">Research paper summary</p>
            <h1 className="mt-2 text-[1.9em] font-bold leading-tight tracking-tight text-slate-900">{paper.title}</h1>
            {authors.length > 0 && <p className="mt-2 text-slate-600">{authors.join(', ')}</p>}
            <p className="mt-2 text-[0.8em] text-slate-500">
              {[
                paper.page_count ? `${paper.page_count} pages` : null,
                summary.generated_at ? `Summary generated ${new Date(summary.generated_at).toLocaleDateString(undefined, { day: 'numeric', month: 'long', year: 'numeric' })}` : null,
                `Language: ${LANGUAGE_NAMES[summary.language] ?? summary.language}`,
                'Page numbers refer to the original PDF',
              ]
                .filter(Boolean)
                .join(' · ')}
            </p>
          </header>

          {brief && (
            <>
              {brief.tldr && (
                <div className="sp-avoid mt-6 rounded-lg border-l-4 border-brand-600 bg-brand-50 px-4 py-3">
                  <p className="text-[0.72em] font-semibold uppercase tracking-[0.12em] text-brand-700">In one sentence</p>
                  <p className="mt-1 text-[1.1em] leading-relaxed text-slate-900">{brief.tldr}</p>
                </div>
              )}

              {brief.key_results.length > 0 && (
                <>
                  <SectionTitle note="every number is checked to appear in the paper">Headline results</SectionTitle>
                  <div className="grid grid-cols-2 gap-3">
                    {brief.key_results.map((result) => (
                      <div key={`${result.value}-${result.description}`} className="sp-avoid rounded-lg border border-slate-200 p-3">
                        <p className="text-[1.6em] font-bold leading-none tracking-tight text-brand-700">{result.value}</p>
                        <p className="mt-1.5 leading-snug text-slate-700">{result.description}</p>
                        <p className="mt-1">
                          <SourceRef source={result} />
                        </p>
                      </div>
                    ))}
                  </div>
                </>
              )}

              <SectionTitle>Problem, gap and method</SectionTitle>
              <div className="space-y-2">
                <Statement label="Problem" statement={brief.problem} />
                <Statement label="Gap in existing work" statement={brief.gap} />
                <Statement label="Proposed method" statement={brief.method} />
              </div>

              {brief.contributions.length > 0 && (
                <>
                  <SectionTitle>Key contributions</SectionTitle>
                  <ol className="space-y-1.5">
                    {brief.contributions.map((item, position) => (
                      <li key={item.text} className="sp-avoid flex gap-3 leading-relaxed">
                        <span className="mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full bg-brand-100 text-[0.75em] font-semibold text-brand-700">
                          {position + 1}
                        </span>
                        <span className="flex-1">
                          {item.text} <SourceRef source={item} />
                        </span>
                      </li>
                    ))}
                  </ol>
                </>
              )}

              {(brief.datasets.length > 0 || brief.metrics.length > 0) && (
                <div className="sp-avoid mt-6 grid grid-cols-2 gap-3">
                  {[
                    { label: 'Datasets', items: brief.datasets },
                    { label: 'Evaluation metrics', items: brief.metrics },
                  ].map((group) => (
                    <div key={group.label} className="rounded-lg border border-slate-200 p-3">
                      <p className="text-[0.72em] font-semibold uppercase tracking-[0.12em] text-slate-500">{group.label}</p>
                      <p className="mt-1.5 flex flex-wrap gap-1.5">
                        {group.items.length > 0 ? (
                          group.items.map((item) => (
                            <span key={item} className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[0.85em]">
                              {item}
                            </span>
                          ))
                        ) : (
                          <span className="text-[0.85em] text-slate-400">Not stated</span>
                        )}
                      </p>
                    </div>
                  ))}
                </div>
              )}

              {brief.limitations.length > 0 && (
                <>
                  <SectionTitle>Limitations</SectionTitle>
                  <ul className="space-y-1.5">
                    {brief.limitations.map((item) => (
                      <li key={item.text} className="sp-avoid flex items-start gap-2 leading-relaxed">
                        <span
                          className={`mt-0.5 shrink-0 rounded-full px-2 py-0.5 text-[0.72em] font-medium ${item.stated_by_authors ? 'bg-amber-50 text-amber-800' : 'bg-slate-100 text-slate-600'}`}
                        >
                          {item.stated_by_authors ? 'Stated by authors' : 'Inferred'}
                        </span>
                        <span className="flex-1">
                          {item.text} <SourceRef source={item} />
                        </span>
                      </li>
                    ))}
                  </ul>
                </>
              )}
            </>
          )}

          {summary.overall_summary && (
            <>
              <SectionTitle>Overview</SectionTitle>
              {summary.overall_summary.split(/\n{2,}/).map((paragraph) => (
                <p key={paragraph.slice(0, 40)} className="mb-2 leading-relaxed">
                  {paragraph}
                </p>
              ))}
            </>
          )}

          {summary.outline.length > 0 && (
            <div className="sp-avoid">
              <SectionTitle>Contents</SectionTitle>
              <ol className="space-y-0.5">
                {summary.outline.map((section, position) => (
                  <li key={`${section.heading}-${position}`} className="flex items-baseline gap-2">
                    <span>{section.heading}</span>
                    <span className="flex-1 border-b border-dotted border-slate-300" />
                    <span className="text-[0.85em] text-slate-500">{pageLabel(section.page_start, section.page_end)}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}

          {summary.section_summaries.length > 0 && (
            <>
              <SectionTitle>Section by section</SectionTitle>
              <div className="space-y-4">
                {summary.section_summaries.map((section, position) => (
                  <section key={`${section.heading}-${position}`}>
                    <div className="flex items-baseline justify-between gap-3">
                      <h3 className="text-[1.05em] font-semibold text-slate-900">{section.heading}</h3>
                      <span className="text-[0.8em] text-slate-400">{pageLabel(section.page_start, section.page_end)}</span>
                    </div>
                    <p className="mt-1 leading-relaxed">
                      {section.summary ||
                        (section.summary_source === 'empty' ? 'No extractable text in this section.' : 'Summary unavailable for this section.')}
                      {section.summary_source === 'verbatim' && (
                        <span className="ml-1 text-[0.8em] text-slate-400">(short section, shown as written)</span>
                      )}
                    </p>
                    {section.subsections && section.subsections.length > 0 && (
                      <div className="mt-2 space-y-2 border-l-2 border-slate-200 pl-3">
                        {section.subsections.map((sub, subPosition) => (
                          <div key={`${sub.heading}-${subPosition}`} className="sp-avoid">
                            <p className="text-[0.95em] font-medium text-slate-900">
                              {sub.heading} <span className="text-[0.8em] font-normal text-slate-400">{pageLabel(sub.page_start, sub.page_end)}</span>
                            </p>
                            <p className="leading-relaxed text-slate-700">{sub.summary || 'Summary unavailable.'}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </section>
                ))}
              </div>
            </>
          )}

          {summary.equations.length > 0 && (
            <>
              <SectionTitle note="images are cropped from the original PDF">Key equations</SectionTitle>
              <div className="space-y-4">
                {summary.equations.map((equation) => {
                  const parts = equation.explanation_parts;
                  return (
                    <div key={equation.number} className="sp-avoid rounded-lg border border-slate-200 p-3">
                      <div className="flex items-baseline justify-between gap-2">
                        <p className="font-semibold text-slate-900">Equation ({equation.number})</p>
                        <span className="text-[0.8em] text-slate-400">
                          {equation.section_title} · p. {equation.page}
                        </span>
                      </div>
                      <div className="mt-2 rounded border border-slate-100 bg-slate-50 p-2">
                        {images[equation.number] ? (
                          <img src={images[equation.number]} alt={`Equation ${equation.number}`} className="mx-auto max-h-[45mm] max-w-full" />
                        ) : (
                          <p className="text-center font-mono text-[0.85em] text-slate-600">{equation.extracted_text}</p>
                        )}
                      </div>
                      {parts ? (
                        <div className="mt-2 space-y-1.5 leading-relaxed">
                          <p>
                            <span className="font-medium text-slate-900">What it computes: </span>
                            {parts.computes}
                          </p>
                          {parts.symbols.length > 0 && (
                            <table className="w-full border-collapse text-[0.9em]">
                              <tbody>
                                {parts.symbols.map((item) => (
                                  <tr key={item.symbol} className="border-t border-slate-100 align-top">
                                    <td className="w-[22%] py-0.5 pr-3 font-mono text-slate-900">{item.symbol}</td>
                                    <td className="py-0.5">{item.meaning}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          )}
                          <p>
                            <span className="font-medium text-slate-900">Why it matters: </span>
                            {parts.why}
                          </p>
                        </div>
                      ) : (
                        <p className="mt-2 text-[0.9em] text-slate-500">{equation.explanation_error || 'Explanation unavailable.'}</p>
                      )}
                    </div>
                  );
                })}
              </div>
            </>
          )}

          {summary.methods.length > 0 && (
            <div className="sp-avoid">
              <SectionTitle>Methods, models and datasets mentioned</SectionTitle>
              <p className="flex flex-wrap gap-1.5">
                {summary.methods.map((method) => (
                  <span key={method} className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[0.85em]">
                    {method}
                  </span>
                ))}
              </p>
            </div>
          )}

          {summary.visual_maps &&
            DIAGRAMS.map(({ key, label }, position) => {
              const diagram: Diagram | null = summary.visual_maps?.[key] ?? null;
              if (!diagram) return null;
              const svg = diagramSvgs[key];
              return (
                <section
                  key={key}
                  className={`sp-diagram ${position === 0 ? 'sp-diagram-first' : 'sp-diagram-compact'}`}
                >
                  <SectionTitle note="each box points to a section of the paper">{label}</SectionTitle>
                  {svg ? (
                    <div data-testid={`print-diagram-${key}`} dangerouslySetInnerHTML={{ __html: svg }} />
                  ) : diagram.items.length > 0 ? (
                    <ol className="list-decimal space-y-1 pl-5">
                      {diagram.items.map((item, position) => (
                        <li key={`${item.label}-${position}`}>
                          {item.label} <span className="text-[0.8em] text-slate-400">({pageLabel(item.page_start, item.page_end)})</span>
                        </li>
                      ))}
                    </ol>
                  ) : (
                    <p className="text-slate-500">{svg === '' ? 'This diagram could not be drawn.' : 'Drawing...'}</p>
                  )}
                </section>
              );
            })}

          <footer className="sp-avoid mt-8 border-t border-slate-200 pt-3 text-[0.75em] leading-relaxed text-slate-500">
            Generated by Marginal (AI Research Paper Assistant) from the paper's own text with a locally run language model.
            Headline result numbers are checked to appear in the paper; limitations marked "Inferred" are not stated by
            the authors. Page numbers refer to the original PDF. Always check important details against the paper itself.
          </footer>
        </article>
      )}
    </div>
  );
}
