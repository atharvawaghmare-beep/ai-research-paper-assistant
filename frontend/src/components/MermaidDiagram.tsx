import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { DiagramNode } from '../lib/paperTools';
import { pageLabel } from '../lib/diagrams';

// Four arrows pointing out to the corners — the usual "full screen" symbol —
// and the same arrows pointing in, to leave it.
function MaximizeIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M16 4h4v4" />
      <path d="M14 10l6-6" />
      <path d="M8 20H4v-4" />
      <path d="M4 20l6-6" />
      <path d="M16 20h4v-4" />
      <path d="M14 14l6 6" />
      <path d="M8 4H4v4" />
      <path d="M4 4l6 6" />
    </svg>
  );
}

function MinimizeIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M5 9h4V5" />
      <path d="M3 3l6 6" />
      <path d="M5 15h4v4" />
      <path d="M3 21l6-6" />
      <path d="M19 9h-4V5" />
      <path d="M15 9l6-6" />
      <path d="M19 15h-4v4" />
      <path d="M15 15l6 6" />
    </svg>
  );
}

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

// The printable summary (SummaryPrintPage) draws the same diagrams with the
// same Mermaid setup, as plain SVG markup without the interactive controls.
export async function renderMermaidSvg(code: string): Promise<string> {
  const mermaid = await loadMermaid();
  renderCount += 1;
  const { svg } = await mermaid.render(`print-diagram-${renderCount}`, code);
  return svg;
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

type FitMode = 'width' | 'screen';
const ZOOM_STEP = 0.25;
const MIN_ZOOM = 0.5;
const MAX_ZOOM = 4;

// The diagram on the whole window: the same SVG (vector, so it stays sharp at
// any size), fitted to the window's width (scroll down for a tall mind map) or
// to the whole screen, with zoom. Rendered in a portal on <body> so the
// summary panel's own scroll box can't clip it.
function FullscreenDiagram({
  svgMarkup,
  title,
  nodesById,
  onNodeClick,
  onClose,
  onDownloadSvg,
  onDownloadPng,
}: {
  svgMarkup: string;
  title: string;
  nodesById: Record<string, DiagramNode>;
  onNodeClick: (node: DiagramNode) => void;
  onClose: () => void;
  onDownloadSvg: () => void;
  onDownloadPng: () => void;
}) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const diagramRef = useRef<HTMLDivElement | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const [fit, setFit] = useState<FitMode>('width');
  const [zoom, setZoom] = useState(1);

  // Esc closes; the page behind doesn't scroll while this is open.
  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    closeButtonRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => {
      document.body.style.overflow = previousOverflow;
      window.removeEventListener('keydown', onKey);
    };
  }, [onClose]);

  // A layout effect, declared before the sizing one below, so the SVG is in
  // place before it is measured and sized.
  useLayoutEffect(() => {
    const container = diagramRef.current;
    if (!container) return;
    container.innerHTML = svgMarkup;
    wireUpNodes(container, nodesById, (node) => {
      onClose();
      onNodeClick(node);
    });
  }, [svgMarkup, nodesById, onNodeClick, onClose]);

  const applySize = useCallback(() => {
    const viewport = viewportRef.current;
    const svg = diagramRef.current?.querySelector('svg');
    if (!viewport || !svg) return;
    const box = svg.viewBox.baseVal;
    const naturalWidth = box?.width || svg.getBoundingClientRect().width;
    const naturalHeight = box?.height || svg.getBoundingClientRect().height;
    if (!naturalWidth || !naturalHeight) return;
    const padding = 64;
    const availableWidth = Math.max(200, viewport.clientWidth - padding);
    const availableHeight = Math.max(200, viewport.clientHeight - padding);
    const base = fit === 'width' ? availableWidth / naturalWidth : Math.min(availableWidth / naturalWidth, availableHeight / naturalHeight);
    const scale = base * zoom;
    svg.style.maxWidth = 'none';
    svg.style.width = `${Math.round(naturalWidth * scale)}px`;
    svg.style.height = `${Math.round(naturalHeight * scale)}px`;
  }, [fit, zoom]);

  useLayoutEffect(() => {
    applySize();
    window.addEventListener('resize', applySize);
    return () => window.removeEventListener('resize', applySize);
  }, [applySize, svgMarkup, nodesById]);

  const toolbarButton =
    'rounded-full border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50';

  return createPortal(
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`${title} — full screen`}
      data-testid="diagram-fullscreen"
      className="fixed inset-0 z-50 flex flex-col bg-white"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-slate-900">{title}</p>
          <p className="text-xs text-slate-500">Click a box to jump to its section · Esc to close</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex overflow-hidden rounded-full border border-slate-200" role="group" aria-label="Fit">
            {(['width', 'screen'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => {
                  setFit(mode);
                  setZoom(1);
                }}
                aria-pressed={fit === mode && zoom === 1}
                className={[
                  'px-3 py-1.5 text-xs font-medium transition',
                  fit === mode && zoom === 1 ? 'bg-slate-900 text-white' : 'bg-white text-slate-600 hover:bg-slate-50',
                ].join(' ')}
              >
                {mode === 'width' ? 'Fit width' : 'Fit screen'}
              </button>
            ))}
          </div>
          <button type="button" className={toolbarButton} aria-label="Zoom out" disabled={zoom <= MIN_ZOOM} onClick={() => setZoom((z) => Math.max(MIN_ZOOM, z - ZOOM_STEP))}>
            −
          </button>
          <span className="w-12 text-center text-xs tabular-nums text-slate-500">{Math.round(zoom * 100)}%</span>
          <button type="button" className={toolbarButton} aria-label="Zoom in" disabled={zoom >= MAX_ZOOM} onClick={() => setZoom((z) => Math.min(MAX_ZOOM, z + ZOOM_STEP))}>
            +
          </button>
          <button type="button" className={toolbarButton} onClick={onDownloadSvg}>
            Download SVG
          </button>
          <button type="button" className={toolbarButton} onClick={onDownloadPng}>
            Download PNG
          </button>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label="Exit full screen"
            title="Exit full screen (Esc)"
            className="grid h-9 w-9 place-items-center rounded-full border border-slate-200 text-slate-700 transition hover:bg-slate-50"
          >
            <MinimizeIcon />
          </button>
        </div>
      </div>
      <div ref={viewportRef} className="flex-1 overflow-auto bg-slate-50">
        <div ref={diagramRef} className="flex min-h-full min-w-fit items-start justify-center p-8 [&_svg]:rounded-xl [&_svg]:bg-white" />
      </div>
    </div>,
    document.body,
  );
}

type MermaidDiagramProps = {
  code: string;
  nodesById: Record<string, DiagramNode>;
  onNodeClick: (node: DiagramNode) => void;
  fileName: string;
  title?: string;
};

export default function MermaidDiagram({ code, nodesById, onNodeClick, fileName, title = 'Diagram' }: MermaidDiagramProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const maximizeButtonRef = useRef<HTMLButtonElement | null>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [error, setError] = useState('');
  const [exportError, setExportError] = useState('');
  const [svgMarkup, setSvgMarkup] = useState('');
  const [fullscreen, setFullscreen] = useState(false);
  const clickRef = useRef(onNodeClick);
  clickRef.current = onNodeClick;
  const forwardClick = useCallback((node: DiagramNode) => clickRef.current(node), []);
  const closeFullscreen = useCallback(() => {
    setFullscreen(false);
    window.setTimeout(() => maximizeButtonRef.current?.focus(), 0);
  }, []);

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
        setSvgMarkup(svg);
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
                ref={maximizeButtonRef}
                type="button"
                data-testid="diagram-maximize"
                onClick={() => setFullscreen(true)}
                disabled={status !== 'ready'}
                aria-label="Open full screen"
                title="Full screen"
                className="flex items-center gap-1.5 rounded-full border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <MaximizeIcon />
                Full screen
              </button>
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
          {fullscreen && svgMarkup && (
            <FullscreenDiagram
              svgMarkup={svgMarkup}
              title={title}
              nodesById={nodesById}
              onNodeClick={forwardClick}
              onClose={closeFullscreen}
              onDownloadSvg={downloadSvg}
              onDownloadPng={() => void downloadPng()}
            />
          )}
        </>
      )}
    </div>
  );
}
