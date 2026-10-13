import type { Diagram, DiagramNode } from './paperTools';

// Turns a validated diagram from the API (nodes + edges, each node tied to a
// section and pages) into Mermaid source. Node ids are replaced with safe
// generated ones (N0, N1, ...) and every label is escaped, so nothing the model
// wrote can break the Mermaid syntax; `nodesById` maps the generated ids back
// to the nodes for click-to-jump.

export type MermaidSource = {
  code: string;
  nodesById: Record<string, DiagramNode>;
};

const WRAP_AT = 26;

function escapeLabel(text: string): string {
  return text
    .replace(/[\r\n]+/g, ' ')
    .replace(/"/g, '#quot;')
    .replace(/</g, '#lt;')
    .replace(/>/g, '#gt;')
    .replace(/\|/g, '#124;');
}

// Long labels are broken onto several lines at word boundaries.
function wrapLabel(text: string, width = WRAP_AT): string {
  const lines: string[] = [];
  let current = '';
  for (const word of text.split(/\s+/).filter(Boolean)) {
    if (current && (current + ' ' + word).length > width) {
      lines.push(current);
      current = word;
    } else {
      current = current ? `${current} ${word}` : word;
    }
  }
  if (current) lines.push(current);
  return lines.map(escapeLabel).join('<br/>');
}

function assignIds(nodes: DiagramNode[]): { idFor: Map<string, string>; nodesById: Record<string, DiagramNode> } {
  const idFor = new Map<string, string>();
  const nodesById: Record<string, DiagramNode> = {};
  nodes.forEach((node, index) => {
    const safeId = `N${index}`;
    idFor.set(node.id, safeId);
    nodesById[safeId] = node;
  });
  return { idFor, nodesById };
}

// The mind map is drawn as a left-to-right tree with Mermaid's flowchart
// renderer rather than its radial `mindmap` diagram: with SVG-text labels
// (needed for PNG export) the mindmap renderer places text outside its boxes.
// Same structure — paper at the root, sections as branches, key points as leaves.
function mindMapSource(diagram: Diagram): MermaidSource {
  const { idFor, nodesById } = assignIds(diagram.nodes);
  const lines = ['flowchart LR'];
  const byKind: Record<string, string[]> = { root: [], branch: [], leaf: [] };
  for (const node of diagram.nodes) {
    const id = idFor.get(node.id) as string;
    const label = wrapLabel(node.label, node.kind === 'root' ? 22 : WRAP_AT);
    const shape = node.kind === 'root' ? `(["${label}"])` : node.kind === 'branch' ? `("${label}")` : `["${label}"]`;
    lines.push(`  ${id}${shape}`);
    (byKind[node.kind] ?? byKind.leaf).push(id);
  }
  for (const edge of diagram.edges) {
    const from = idFor.get(edge.from);
    const to = idFor.get(edge.to);
    if (from && to) lines.push(`  ${from} --- ${to}`);
  }
  // Class names are prefixed: Mermaid turns `classDef X` into CSS `.X > *`, and
  // its own top-level SVG group is class "root" — a classDef named "root" filled
  // every edge path in the diagram.
  lines.push(
    '  linkStyle default stroke:#a5b4fc,stroke-width:1.5px',
    '  classDef mmRoot fill:#4f46e5,stroke:#4338ca,color:#ffffff,font-weight:600',
    '  classDef mmBranch fill:#e0e7ff,stroke:#818cf8,color:#1e1b4b',
    '  classDef mmLeaf fill:#ffffff,stroke:#cbd5e1,color:#334155',
  );
  const classFor: Record<string, string> = { root: 'mmRoot', branch: 'mmBranch', leaf: 'mmLeaf' };
  for (const [kind, ids] of Object.entries(byKind)) {
    if (ids.length) lines.push(`  class ${ids.join(',')} ${classFor[kind]}`);
  }
  return { code: lines.join('\n'), nodesById };
}

function flowchartSource(diagram: Diagram, direction: 'LR' | 'TD'): MermaidSource {
  const { idFor, nodesById } = assignIds(diagram.nodes);
  const lines = [`flowchart ${direction}`];
  for (const node of diagram.nodes) {
    const text = node.step ? `${node.step}: ${node.label}` : node.label;
    lines.push(`  ${idFor.get(node.id)}["${wrapLabel(text)}"]`);
  }
  for (const edge of diagram.edges) {
    const from = idFor.get(edge.from);
    const to = idFor.get(edge.to);
    if (!from || !to) continue;
    lines.push(edge.label ? `  ${from} -->|"${escapeLabel(edge.label)}"| ${to}` : `  ${from} --> ${to}`);
  }
  return { code: lines.join('\n'), nodesById };
}

export function toMermaid(diagram: Diagram): MermaidSource {
  if (diagram.type === 'mind_map') return mindMapSource(diagram);
  return flowchartSource(diagram, diagram.type === 'research_flow' ? 'LR' : 'TD');
}

export function pageLabel(start: number, end: number): string {
  return start === end ? `p. ${start}` : `pp. ${start}-${end}`;
}
