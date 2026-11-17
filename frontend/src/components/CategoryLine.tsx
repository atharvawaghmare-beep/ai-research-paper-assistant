// The category classifier's view of a paper, shown the same way on every page
// (paper page, recommendation cards, alerts bell, Discover):
// "Primary: cs.CV 91% · also cs.LG 64%" — calibrated percentages; hover a code
// for its full name.

export type CategoryScore = { category: string; name: string; probability: number };
export type CategoryPredictions = {
  available: boolean;
  calibrated: boolean;
  primary: CategoryScore | null;
  also_relevant: CategoryScore[];
};

const pct = (p: number) => `${Math.round(p * 100)}%`;

export default function CategoryLine({ predictions, className = '' }: { predictions: CategoryPredictions | null | undefined; className?: string }) {
  if (!predictions?.available || !predictions.primary) return null;
  return (
    <p
      data-testid="category-line"
      className={`flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-500 ${className}`}
      title="Predicted by the category classifier from the title and abstract (calibrated probabilities)"
    >
      <span title={predictions.primary.name}>
        Primary: <b className="font-semibold text-slate-700">{predictions.primary.category}</b> {pct(predictions.primary.probability)}
      </span>
      {predictions.also_relevant.length > 0 && (
        <span>
          · also{' '}
          {predictions.also_relevant.map((c, i) => (
            <span key={c.category} title={c.name}>
              {i > 0 && ', '}
              {c.category} {pct(c.probability)}
            </span>
          ))}
        </span>
      )}
    </p>
  );
}
