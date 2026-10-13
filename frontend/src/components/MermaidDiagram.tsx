import { useEffect, useRef, useState } from 'react';
import type { DiagramNode } from '../lib/paperTools';
import { pageLabel } from '../lib/diagrams';

type MermaidApi = typeof import('mermaid').default;

// Mermaid is large, so it's loaded only when a diagram is first shown. Labels
// are rendered as SVG text (htmlLabels off) so the PNG export can draw the SVG
// onto a canvas — HTML labels inside <foreignObject> would taint it.
let mermaidPromise: Promise<MermaidApi> | null = null;
let renderCount = 0;

function loadMermaid(): Promise<MermaidApi> {
  if (!mermaidPromise) {
    mermaidPromise = import('mermaid').then(({ default: mermaid }) => {
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        // The app's indigo palette (tailwind brand-*) instead of Mermaid's greys.
        theme: 'base',
        themeVariables: {
          primaryColor: '#eef2ff',
          primaryBorderColor: '#818cf8',
          primaryTextColor: '#0f172a',
          lineColor: '#94a3b8',
          edgeLabelBackground: '#ffffff',
          fontSize: '14px',
        },
        fontFamily: 'Inter, system-ui, sans-serif',
        htmlLabels: false,
        flowchart: { htmlLabels: false, useMaxWidth: true },
      });
      return mermaid;
    });
  }
  return mermaidPromise;
}

const normalize = (text: string) => text.toLowerCase().replace(/[^a-z0-9]/g, '');

function wireUpNodes(
  container: HTMLElement,
  nodesById: Record<string, DiagramNode>,
  onNodeClick: (node: DiagramNode) => void,
): number {
  const byLabel = new Map(Object.entries(nodesById).map(([id, node]) => [normalize(node.label), id]));
  let wired = 0;
  container.querySelectorAll<SVGGElement>('g.node, g.mindmap-node').forEach((element) => {
    // Flowchart node elements carry the generated id ("flowchart-N3-0"); for
    // anything else, fall back to matching the node's text.
    const idMatch = element.id.match(/(?:^|[-_])(N\d+)(?:[-_]|$)/);
    const key = idMatch && nodesById[idMatch[1]] ? idMatch[1] : byLabel.get(normalize(element.textContent ?? ''));
    const node = key ? nodesById[key] : undefined;
    if (!node || node.section_index === null) return;
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
    title.textContent = `Go to this section (${pageLabel(node.page_start, node.page_end)})`;
    element.appendChild(title);
    element.style.cursor = 'pointer';
    element.setAttribute('tabindex', '0');
    element.setAttribute('role', 'button');
    element.addEventListener('click', () => onNodeClick(node));
    element.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        onNodeClick(node);
      }
    });
    wired += 1;
  });
  return wired;
}

function download(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function standaloneSvg(svg: SVGSVGElement): { markup: string; width: number; height: number } {
  const clone = svg.cloneNode(true) as SVGSVGElement;
  const box = svg.viewBox.baseVal;
  const width = Math.ceil(box?.width || svg.getBoundingClientRect().width);
  const height = Math.ceil(box?.height || svg.getBoundingClientRect().height);
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', String(width));
  clone.setAttribute('height', String(height));
  clone.style.maxWidth = '';
  clone.querySelectorAll('title').forEach((title) => title.remove());
  return { markup: new XMLSerializer().serializeToString(clone), width, height };
}

type MermaidDiagramProps = {
  code: string;
  nodesById: Record<string, DiagramNode>;
  onNodeClick: (node: DiagramNode) => void;
  fileName: string;
};

export default function MermaidDiagram({ code, nodesById, onNodeClick, fileName }: MermaidDiagramProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState('');
  const [exportError, setExportError] = useState('');
  const clickRef = useRef(onNodeClick);
  clickRef.current = onNodeClick;

  useEffect(() => {
    let cancelled = false;
    setStatus('loading');
    setError('');

    async function render() {
      try {
        const mermaid = await loadMermaid();
        renderCount += 1;
        const { svg } = await mermaid.render(`structured-diagram-${renderCount}`, code);
        if (cancelled || !containerRef.current) return;
        containerRef.current.innerHTML = svg;
        wireUpNodes(containerRef.current, nodesById, (node) => clickRef.current(node));
        setStatus('ready');
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'The diagram could not be drawn');
        setStatus('error');
      }
    }

    void render();
    return () => {
      cancelled = true;
    };
  }, [code, nodesById]);

  function svgElement(): SVGSVGElement | null {
    return containerRef.current?.querySelector('svg') ?? null;
  }

  function downloadSvg() {
    const svg = svgElement();
    if (!svg) return;
    download(new Blob([standaloneSvg(svg).markup], { type: 'image/svg+xml' }), `${fileName}.svg`);
  }

  async function downloadPng() {
    const svg = svgElement();
    if (!svg) return;
    setExportError('');
    try {
      const { markup, width, height } = standaloneSvg(svg);
      const image = new Image();
      image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(markup)}`;
      await image.decode();
      const scale = 2;
      const canvas = document.createElement('canvas');
      canvas.width = width * scale;
      canvas.height = height * scale;
      const context = canvas.getContext('2d');
      if (!context) throw new Error('Canvas is not available');
      context.fillStyle = '#ffffff';
      context.fillRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
      if (!blob) throw new Error('PNG encoding failed');
      download(blob, `${fileName}.png`);
    } catch {
      setExportError('PNG export failed in this browser — the SVG download works everywhere.');
    }
  }

  return (
    <div className="space-y-3">
      {status === 'error' ? (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700">
          The diagram could not be drawn: {error}
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-slate-500">Click a box to jump to the section it comes from.</p>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={downloadSvg}
                disabled={status !== 'ready'}
                className="rounded-full border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Download SVG
              </button>
              <button
                type="button"
                onClick={() => void downloadPng()}
                disabled={status !== 'ready'}
                className="rounded-full border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                Download PNG
              </button>
            </div>
          </div>
          {exportError && <p className="text-xs text-rose-600">{exportError}</p>}
          {status === 'loading' && <div className="py-10 text-center text-sm text-slate-500">Drawing the diagram...</div>}
          <div
            ref={containerRef}
            data-testid="mermaid-diagram"
            className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-4 [&_svg]:mx-auto"
          />
        </>
      )}
    </div>
  );
}
