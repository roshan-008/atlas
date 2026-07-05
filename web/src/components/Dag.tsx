import { useEffect, useMemo, useState } from "react";
import type { DagNode } from "../lib/types";

const PAL = {
  surface: "#fcfbf7", line: "#d2cdba", ink: "#1b2230", ink2: "#474d5c",
  muted: "#8a897d", coral: "#cc785c", navy: "#26374f", teal: "#2f8b8b",
  good: "#3c8a67",
};
const W = 158, H = 54, COL = 224, ROW = 84;
const VGAP_X = 190, VGAP_Y = 100;
const PAD = 20;

export default function Dag({
  nodes, selected, onSelect, executed, vertical = false,
}: {
  nodes: DagNode[]; selected: string | null; onSelect: (id: string) => void;
  executed?: string | string[] | null; vertical?: boolean;
}) {
  const [revealed, setRevealed] = useState(false);

  // normalize executed to a Set for fast lookup
  const execSet = useMemo<Set<string>>(() => {
    if (!executed) return new Set();
    if (typeof executed === "string") return new Set([executed]);
    return new Set(executed);
  }, [executed]);

  // longest-path depth per node → layered layout
  const { pos, layers } = useMemo(() => {
    const byId = new Map(nodes.map((n) => [n.node_id, n]));
    const depth = new Map<string, number>();
    const d = (id: string): number => {
      if (depth.has(id)) return depth.get(id)!;
      depth.set(id, 0);
      const n = byId.get(id);
      const v = !n || n.depends_on.length === 0 ? 0 : 1 + Math.max(...n.depends_on.map(d));
      depth.set(id, v);
      return v;
    };
    nodes.forEach((n) => d(n.node_id));
    const layers = new Map<number, string[]>();
    nodes.forEach((n) => {
      const dp = depth.get(n.node_id)!;
      if (!layers.has(dp)) layers.set(dp, []);
      layers.get(dp)!.push(n.node_id);
    });
    const maxLayer = Math.max(...[...layers.values()].map((l) => l.length));
    const pos = new Map<string, { x: number; y: number; depth: number }>();
    if (vertical) {
      const cx = PAD + ((maxLayer - 1) * VGAP_X) / 2 + W / 2;
      for (const [dp, ids] of layers) {
        ids.forEach((id, i) => {
          const x = cx + (i - (ids.length - 1) / 2) * VGAP_X - W / 2;
          pos.set(id, { x, y: PAD + dp * VGAP_Y, depth: dp });
        });
      }
    } else {
      const cy = PAD + ((maxLayer - 1) * ROW) / 2 + H / 2;
      for (const [dp, ids] of layers) {
        ids.forEach((id, i) => {
          const y = cy + (i - (ids.length - 1) / 2) * ROW - H / 2;
          pos.set(id, { x: PAD + dp * COL, y, depth: dp });
        });
      }
    }
    return { pos, layers };
  }, [nodes, vertical]);

  useEffect(() => {
    const id = requestAnimationFrame(() => setRevealed(true));
    return () => cancelAnimationFrame(id);
  }, []);

  const maxDepth = Math.max(...[...pos.values()].map((p) => p.depth));
  const maxLayer = Math.max(...[...layers.values()].map((l) => l.length));
  const width = vertical
    ? PAD * 2 + Math.max(1, maxLayer - 1) * VGAP_X + W
    : PAD * 2 + maxDepth * COL + W;
  const height = vertical
    ? PAD * 2 + maxDepth * VGAP_Y + H
    : PAD * 2 + Math.max(1, maxLayer) * ROW;

  const isPath = (a: string, b: string) => selected != null && (a === selected || b === selected);

  return (
    <svg className="dag-svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img">
      {/* edges */}
      {nodes.flatMap((n) =>
        n.depends_on.map((dep) => {
          const p = pos.get(dep), c = pos.get(n.node_id);
          if (!p || !c) return null;
          const hot = isPath(dep, n.node_id);
          let dpath: string;
          if (vertical) {
            const x1 = p.x + W / 2, y1 = p.y + H, x2 = c.x + W / 2, y2 = c.y;
            const my = (y1 + y2) / 2;
            dpath = `M ${x1} ${y1} C ${x1} ${my}, ${x2} ${my}, ${x2} ${y2}`;
          } else {
            const x1 = p.x + W, y1 = p.y + H / 2, x2 = c.x, y2 = c.y + H / 2;
            const mx = (x1 + x2) / 2;
            dpath = `M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}`;
          }
          return (
            <path
              key={dep + "-" + n.node_id}
              d={dpath}
              fill="none"
              stroke={hot ? PAL.coral : PAL.line}
              strokeWidth={hot ? 2 : 1.5}
              style={{ opacity: revealed ? 1 : 0, transition: `opacity .5s ${c.depth * 100}ms` }}
            />
          );
        })
      )}
      {/* nodes */}
      {nodes.map((n) => {
        const p = pos.get(n.node_id)!;
        const sel = selected === n.node_id;
        const exec = execSet.has(n.node_id);
        const terminal = n.node_id === nodes[nodes.length - 1].node_id;
        const accent = exec ? PAL.good : n.branch ? PAL.coral : terminal ? PAL.teal : PAL.navy;
        return (
          <g
            key={n.node_id}
            className="node-box"
            transform={`translate(${p.x}, ${p.y})`}
            onClick={() => onSelect(n.node_id)}
            style={{ opacity: revealed ? 1 : 0, transition: `opacity .45s ${p.depth * 110}ms` }}
          >
            <rect
              width={W} height={H} rx={12}
              fill={sel ? "#fbf3ef" : exec ? "#eef7f0" : PAL.surface}
              stroke={sel ? PAL.coral : exec ? PAL.good : PAL.line}
              strokeWidth={sel || exec ? 2 : 1.2}
              strokeDasharray={n.branch && !exec && !sel ? "5 3" : undefined}
            />
            <rect width={4} height={H} rx={2} fill={accent} />
            {exec && <text x={W - 13} y={H - 8} fontSize={11} fill={PAL.good} textAnchor="end">✓</text>}
            {n.branch && !exec && <text x={W - 11} y={H - 8} fontSize={10} fill={PAL.coral} textAnchor="end" fontWeight={700}>▶</text>}
            <text x={16} y={22} fontSize={9} fill={PAL.muted} letterSpacing="0.06em">
              {n.node_id.toUpperCase().slice(0, 20)}
            </text>
            <text x={16} y={38} fontSize={12} fill={PAL.ink} fontWeight={600}>
              {n.name.length > 20 ? n.name.slice(0, 19) + "…" : n.name}
            </text>
            {sel && (
              <g stroke={PAL.coral} strokeWidth={1.2} fill="none" opacity={0.8}>
                <circle cx={W - 15} cy={16} r={6} />
                <path d={`M ${W - 15} 7 v4 M ${W - 15} 21 v4 M ${W - 24} 16 h4 M ${W - 6} 16 h4`} />
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}
