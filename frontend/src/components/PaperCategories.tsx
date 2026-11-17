import { useEffect, useState } from 'react';
import CategoryLine, { type CategoryPredictions } from './CategoryLine';

// The paper's predicted arXiv categories from the category classifier —
// "Primary: cs.CV 81% · also cs.LG 64%" — shown under the paper's title, in the
// same format as recommendation cards, the alerts bell and Discover.

type PaperCategoriesResponse = CategoryPredictions & { version: string; arxiv_categories: string[] };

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

  return (
    <div data-testid="paper-categories">
      <CategoryLine predictions={data} className="mt-1" />
    </div>
  );
}
