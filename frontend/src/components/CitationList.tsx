import { useState } from 'react';
import type { Citation } from '../lib/chat';

function pageLabel(citation: { page_start: number; page_end: number }): string {
  return citation.page_start === citation.page_end
    ? `page ${citation.page_start}`
    : `pages ${citation.page_start}-${citation.page_end}`;
}

function shortPageLabel(citation: { page_start: number; page_end: number }): string {
  return citation.page_start === citation.page_end
    ? `p. ${citation.page_start}`
    : `pp. ${citation.page_start}–${citation.page_end}`;
}

type CitationListProps = {
  citations: Citation[] | null | undefined;
  idPrefix: string;
  // Phase 23 (optional): where a "From the paper summary" citation ([P#])
  // leads — the Summary tab, opened at that section. Without it, those
  // citations expand to show their text like any other.
  onSummaryCitation?: (citation: Citation) => void;
  // Optional: the chat covers several papers, so name the paper on every
  // citation even when this one answer happens to cite only one of them.
  multiPaper?: boolean;
};

export default function CitationList({ citations, idPrefix, onSummaryCitation, multiPaper = false }: CitationListProps) {
  const [expanded, setExpanded] = useState<Set<string>>(new Set());

  if (!citations || citations.length === 0) {
    return null;
  }

  // When a session spans multiple papers (Phase 4), the same page number can
  // exist in more than one of them — show which paper each citation is from
  // so the label doesn't read as ambiguous.
  const isMultiPaper = multiPaper || new Set(citations.map((citation) => citation.paper_id)).size > 1;

  function toggle(key: string) {
    setExpanded((current) => {
      const next = new Set(current);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  }

  return (
    <div className="mt-2 flex flex-wrap gap-2">
      {citations.map((citation) => {
        const isSummary = citation.kind === 'summary';
        const key = `${idPrefix}:${isSummary ? 'P' : 'S'}${citation.marker}`;
        const isExpanded = expanded.has(key);
        // Spelled out rather than abbreviated ("S1 · pp. 1-2") so the label is
        // self-explanatory to someone who has never seen this UI before.
        const label = isSummary
          ? `From the paper summary${isMultiPaper ? ` of ${citation.paper_title}` : ''}, ${shortPageLabel(citation)}`
          : isMultiPaper
            ? `Source ${citation.marker} — ${citation.paper_title}, ${pageLabel(citation)}`
            : `Source ${citation.marker}, ${pageLabel(citation)}`;
        const jumps = isSummary && onSummaryCitation;
        return (
          <div key={key} className="max-w-full">
            <button
              type="button"
              data-testid={isSummary ? 'summary-citation' : 'passage-citation'}
              onClick={() => (jumps ? onSummaryCitation(citation) : toggle(key))}
              title={isSummary ? citation.snippet : undefined}
              className={[
                'inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-medium transition',
                isSummary
                  ? 'border-emerald-100 bg-emerald-50 text-emerald-700 hover:bg-emerald-100'
                  : 'border-brand-100 bg-brand-50 text-brand-700 hover:bg-brand-100',
              ].join(' ')}
            >
              {label}
              <span className={isSummary ? 'text-emerald-400' : 'text-brand-400'}>{jumps ? '→' : isExpanded ? '▲' : '▼'}</span>
            </button>
            {isExpanded && (
              <blockquote className="mt-1 max-w-sm rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-xs leading-5 text-slate-600">
                “{citation.snippet.trim()}”
              </blockquote>
            )}
          </div>
        );
      })}
    </div>
  );
}
