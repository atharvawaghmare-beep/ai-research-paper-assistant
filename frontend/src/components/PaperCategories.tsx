import { useEffect, useState } from 'react';

// Phase 27: the paper's predicted arXiv categories from the active classifier
// (CLASSIFIER_VERSION on the backend) — "Primary: cs.CV 81% · also cs.LG 64%",
// with the classifier version shown so v1 and v2 can be compared.

type CategoryScore = { category: string; name: string; probability: number };
type PaperCategoriesResponse = {
  version: string;
  available: boolean;
  calibrated: boolean;
  primary: CategoryScore | null;
  also_relevant: CategoryScore[];
  arxiv_categories: string[];
};

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1';

export default function PaperCategories({ token, paperId, ready }: { token: string; paperId: string; ready: boolean }) {
  const [data, setData] = useState<PaperCategoriesResponse | null>(null);

  useEffect(() => {
    if (!ready) return;
    let cancelled = false;
    fetch(`${apiBaseUrl}/papers/${paperId}/categories`, { headers: { Authorization: `Bearer ${token}` } })
      .then((response) => (response.ok ? response.json() : null))
      .then((body) => !cancelled && setData(body))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [token, paperId, ready]);

  if (!data?.available || !data.primary) return null;
  const pct = (p: number) => `${Math.round(p * 100)}%`;
  return (
    <p data-testid="paper-categories" className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-500">
      <span title={data.primary.name}>
        Primary: <b className="font-semibold text-slate-700">{data.primary.category}</b> {pct(data.primary.probability)}
      </span>
      {data.also_relevant.length > 0 && (
        <span>
          · also{' '}
          {data.also_relevant.map((c, i) => (
            <span key={c.category} title={c.name}>
              {i > 0 && ', '}
              {c.category} {pct(c.probability)}
            </span>
          ))}
        </span>
      )}
      <span className="rounded-full border border-slate-200 px-2 py-0.5 text-[11px] text-slate-400">
        classifier {data.version}
        {data.calibrated ? ', calibrated' : ''}
      </span>
    </p>
  );
}
