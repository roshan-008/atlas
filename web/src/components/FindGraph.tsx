import { useEffect, useMemo, useState } from "react";
import type { GraphEdge, GraphNode } from "../lib/types";

const PAL = { surface: "#fcfbf7", line: "#d2cdba", ink: "#1b2230", muted: "#8a897d", coral: "#cc785c", navy: "#26374f", teal: "#2f8b8b" };
const COL = 250, ROW = 46, PAD = 18;
const w = (k: string) => (k === "idea" ? 150 : k === "query" ? 150 : 210);
const H = 34;

export default function FindGraph({ nodes, edges }: { nodes: GraphNode[]; edges: GraphEdge[] }) {
  const [reveal, setReveal] = useState(false);
  const [hot, setHot] = useState<string | null>(null);

  const { pos, width, height } = useMemo(() => {
    const cols: Record<string, GraphNode[]> = { idea: [], query: [], paper: [] };
    nodes.forEach((n) => cols[n.kind]?.push(n));
    const maxRows = Math.max(cols.idea.length, cols.query.length, cols.paper.length, 1);
    const cy = PAD + ((maxRows - 1) * ROW) / 2;
    const colX = { idea: PAD, query: PAD + COL, paper: PAD + COL * 2 };
    const pos = new Map<string, { x: number; y: number; n: GraphNode }>();
    (["idea", "query", "paper"] as const).forEach((k) => {
      const list = cols[k];
      list.forEach((n, i) => {
        const y = cy + (i - (list.length - 1) / 2) * ROW;
        pos.set(n.id, { x: colX[k], y, n });
      });
    });
    return { pos, width: PAD * 2 + COL * 2 + w("paper"), height: PAD * 2 + maxRows * ROW };
  }, [nodes]);

  useEffect(() => { const id = requestAnimationFrame(() => setReveal(true)); return () => cancelAnimationFrame(id); }, []);

  const color = (k: string) => (k === "idea" ? PAL.coral : k === "query" ? PAL.navy : PAL.teal);
  const connected = (id: string) => hot != null && (id === hot || edges.some((e) => (e.from === hot && e.to === id) || (e.to === hot && e.from === id)));

  return (
    <svg className="dag-svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img">
      {edges.map((e, i) => {
        const a = pos.get(e.from), b = pos.get(e.to);
        if (!a || !b) return null;
        const x1 = a.x + w(a.n.kind), y1 = a.y + H / 2, x2 = b.x, y2 = b.y + H / 2, mx = (x1 + x2) / 2;
        const on = hot != null && (e.from === hot || e.to === hot);
        return (
          <path key={i} d={`M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`} fill="none"
            stroke={on ? PAL.coral : PAL.line} strokeWidth={on ? 1.8 : 1}
            style={{ opacity: reveal ? (hot && !on ? 0.3 : 1) : 0, transition: "opacity .5s" }} />
        );
      })}
      {[...pos.values()].map(({ x, y, n }, i) => {
        const dim = hot != null && !connected(n.id);
        const sz = n.kind === "paper" && n.similarity != null ? 0.5 + n.similarity : 1;
        return (
          <g key={n.id} transform={`translate(${x}, ${y})`} onMouseEnter={() => setHot(n.id)} onMouseLeave={() => setHot(null)}
            style={{ opacity: reveal ? (dim ? 0.4 : 1) : 0, transition: `opacity .4s ${i * 30}ms`, cursor: "pointer" }}>
            <rect width={w(n.kind)} height={H} rx={n.kind === "idea" ? 9 : 8} fill={PAL.surface} stroke={color(n.kind)} strokeWidth={n.kind === "paper" ? Math.min(2.4, sz) : 1.4} />
            <rect width={4} height={H} rx={2} fill={color(n.kind)} />
            <text x={13} y={H / 2 + 4} fontSize={n.kind === "idea" ? 11 : 10.5} fill={PAL.ink} fontWeight={n.kind === "idea" ? 700 : 500}>
              {n.label.length > (n.kind === "paper" ? 30 : 20) ? n.label.slice(0, n.kind === "paper" ? 29 : 19) + "…" : n.label || "(untitled)"}
            </text>
            {n.kind === "paper" && n.cited_by != null && n.cited_by > 0 && (
              <text x={w("paper") - 10} y={H / 2 + 4} fontSize={9} fill={PAL.muted} textAnchor="end">▲{n.cited_by}</text>
            )}
          </g>
        );
      })}
    </svg>
  );
}
