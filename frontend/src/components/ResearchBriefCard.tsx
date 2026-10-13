import { pageLabel } from '../lib/diagrams';
import type { BriefSourceRef, BriefStatement, ResearchBrief } from '../lib/paperTools';

// The research brief at the top of the structured summary: TL;DR, headline
// results (each number verified to occur in the paper), problem/gap/method,
// contributions, datasets & metrics, limitations — every item links to the
// section and pages it comes from.

function SourceLink({ source, onSectionClick }: { source: BriefSourceRef; onSectionClick: (index: number) => void }) {
  const label = source.section_index === null ? 'whole paper' : pageLabel(source.page_start, source.page_end);
  if (source.section_index === null) {
    return <span className="whitespace-nowrap text-xs text-slate-400">{label}</span>;
  }
  return (
    <button
      type="button"
      onClick={() => onSectionClick(source.section_index as number)}
      title="Go to the section this comes from"
      className="whitespace-nowrap rounded-full border border-brand-100 bg-white px-2 py-0.5 text-xs font-medium text-brand-700 transition hover:border-brand-300 hover:bg-brand-50"
    >
      {label}
    </button>
  );
}

function StatementRow({
  label,
  statement,
  onSectionClick,
}: {
  label: string;
  statement: BriefStatement | null;
  onSectionClick: (index: number) => void;
}) {
  if (!statement) return null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">{label}</p>
        <SourceLink source={statement} onSectionClick={onSectionClick} />
      </div>
      <p className="mt-2 text-[15px] leading-7 text-slate-800">{statement.text}</p>
    </div>
  );
}

type ResearchBriefCardProps = {
  brief: ResearchBrief;
  translatedTextClass: string;
  onSectionClick: (index: number) => void;
};

export default function ResearchBriefCard({ brief, translatedTextClass, onSectionClick }: ResearchBriefCardProps) {
  if (brief.status !== 'ok') {
    return (
      <section className="rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-800">
        {brief.error || 'The research brief could not be written for this paper.'}
      </section>
    );
  }

  return (
    <section data-testid="research-brief" aria-labelledby="research-brief-title" className={`space-y-4 ${translatedTextClass}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 id="research-brief-title" className="text-base font-semibold text-slate-900">
          Research brief
        </h3>
        <p className="text-xs text-slate-500">Every item links to its source pages · result numbers are checked against the paper</p>
      </div>

      {brief.tldr && (
        <div className="rounded-xl border border-brand-100 bg-brand-50 px-5 py-4">
          <p className="text-xs font-semibold uppercase tracking-[0.12em] text-brand-700">In one sentence</p>
          <p className="mt-1.5 text-base leading-7 text-slate-900">{brief.tldr}</p>
        </div>
      )}

      {brief.key_results.length > 0 && (
        <div>
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">Headline results</p>
          <div className="grid gap-3 sm:grid-cols-2">
            {brief.key_results.map((result) => (
              <div
                key={`${result.value}-${result.description}`}
                data-testid="brief-result"
                className="flex flex-col justify-between gap-2 rounded-xl border border-slate-200 bg-white p-4"
              >
                <div>
                  <p className="text-2xl font-semibold tracking-tight text-brand-700">{result.value}</p>
                  <p className="mt-1 text-sm leading-6 text-slate-700">{result.description}</p>
                </div>
                <div>
                  <SourceLink source={result} onSectionClick={onSectionClick} />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid gap-3 lg:grid-cols-3">
        <StatementRow label="Problem" statement={brief.problem} onSectionClick={onSectionClick} />
        <StatementRow label="Gap in existing work" statement={brief.gap} onSectionClick={onSectionClick} />
        <StatementRow label="Proposed method" statement={brief.method} onSectionClick={onSectionClick} />
      </div>

      {brief.contributions.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">Key contributions</p>
          <ol className="mt-2 space-y-2">
            {brief.contributions.map((contribution, position) => (
              <li key={contribution.text} className="flex items-start gap-3 text-[15px] leading-7 text-slate-800">
                <span className="mt-1 grid h-5 w-5 shrink-0 place-items-center rounded-full bg-brand-100 text-xs font-semibold text-brand-700">
                  {position + 1}
                </span>
                <span className="flex-1">{contribution.text}</span>
                <span className="mt-1">
                  <SourceLink source={contribution} onSectionClick={onSectionClick} />
                </span>
              </li>
            ))}
          </ol>
        </div>
      )}

      {(brief.datasets.length > 0 || brief.metrics.length > 0) && (
        <div className="grid gap-3 md:grid-cols-2">
          {[
            { label: 'Datasets', items: brief.datasets },
            { label: 'Evaluation metrics', items: brief.metrics },
          ]
            .filter((group) => group.items.length > 0)
            .map((group) => (
              <div key={group.label} className="rounded-xl border border-slate-200 bg-white p-4">
                <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">{group.label}</p>
                <div className="mt-2 flex flex-wrap gap-2">
                  {group.items.map((item) => (
                    <span key={item} className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-sm text-slate-700">
                      {item}
                    </span>
                  ))}
                </div>
              </div>
            ))}
        </div>
      )}

      {brief.limitations.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <p className="text-xs font-semibold uppercase tracking-[0.12em] text-slate-500">Limitations</p>
          <ul className="mt-2 space-y-2">
            {brief.limitations.map((limitation) => (
              <li key={limitation.text} className="flex flex-wrap items-start gap-x-3 gap-y-1 text-[15px] leading-7 text-slate-800">
                <span
                  title={
                    limitation.stated_by_authors
                      ? 'The paper itself raises this limitation.'
                      : "Inferred from the paper — the authors don't state it as a limitation."
                  }
                  className={[
                    'mt-1 shrink-0 rounded-full px-2 py-0.5 text-xs font-medium',
                    limitation.stated_by_authors ? 'bg-amber-50 text-amber-800' : 'bg-slate-100 text-slate-600',
                  ].join(' ')}
                >
                  {limitation.stated_by_authors ? 'Stated by authors' : 'Inferred'}
                </span>
                <span className="min-w-0 flex-1">{limitation.text}</span>
                <span className="mt-1">
                  <SourceLink source={limitation} onSectionClick={onSectionClick} />
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
