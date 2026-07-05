import { useMemo, useState } from "react";
import type { DagNode, ExecResult, FindResult } from "../lib/types";
import { runExecute, runFind } from "../lib/api";
import FindGraph from "./FindGraph";
import Dag from "./Dag";

const EXAMPLE = "VQ-VAE for CelebA: a vector-quantized autoencoder that learns discrete latent codes for face image generation.";

function verdictTone(v: string): "clay" | "warn" | "good" {
  const u = v.toUpperCase();
  if (u.startsWith("NO_")) return "good";
  if (u.includes("PARTIAL")) return "warn";
  return "clay";
}
const VerdictPill = ({ v }: { v: string }) => (
  <span className={"pill " + verdictTone(v)}><span className="lamp" />{v.replace(/_/g, " ")}</span>
);

function PlanDetail({ node }: { node: DagNode | null }) {
  if (!node) return null;
  return (
    <div className="node-detail">
      <div className="nd-name">{node.name}{node.branch && <span className="brtag">branch</span>}</div>
      <div className="nd-id">{node.node_id}</div>
      <div className="nd-k">Action</div>
      <div className="nd-v">{node.action}</div>
      {node.depends_on.length > 0 && (<><div className="nd-k">Depends on</div><div className="chiplist">{node.depends_on.map((d) => <span key={d}>{d}</span>)}</div></>)}
      {node.outputs.length > 0 && (<><div className="nd-k">Produces</div><div className="chiplist">{node.outputs.map((o) => <span key={o}>{o}</span>)}</div></>)}
      {node.success_criteria && (<><div className="nd-k">Success criteria</div><div className="nd-v">{node.success_criteria}</div></>)}
    </div>
  );
}

export default function Find() {
  const [idea, setIdea] = useState(EXAMPLE);
  const [res, setRes] = useState<FindResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [planSel, setPlanSel] = useState<string | null>(null);
  const [execFirst, setExecFirst] = useState<string | null>(null);
  const [exec, setExec] = useState<ExecResult | null>(null);
  const [execLoading, setExecLoading] = useState(false);

  const run = () => {
    if (!idea.trim()) return;
    setLoading(true); setError(null); setRes(null); setPlanSel(null); setExecFirst(null); setExec(null);
    runFind(idea).then(setRes).catch((e) => setError(String(e.message || e))).finally(() => setLoading(false));
  };

  const execute = (branchName: string) => {
    setExecLoading(true); setExec(null);
    runExecute(branchName).then(setExec).catch((e) => setError(String(e.message || e))).finally(() => setExecLoading(false));
  };

  const onPlanSelect = (id: string) => {
    setPlanSel(id);
    const n = res?.plan.nodes.find((x) => x.node_id === id);
    if (n?.branch) setExecFirst(id);
  };

  const providerTotals = useMemo(() => {
    const m = new Map<string, number>();
    res?.stages.forEach((s) => m.set(s.provider, (m.get(s.provider) || 0) + s.found));
    return [...m.entries()];
  }, [res]);

  return (
    <>
      <div className="field" style={{ marginTop: 24 }}>
        <label>Research statement</label>
        <textarea rows={3} value={idea} onChange={(e) => setIdea(e.target.value)} spellCheck={false}
          placeholder="Describe the idea in a sentence or two — e.g. a diffusion model for protein backbones…"
          onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) run(); }} />
      </div>
      <div className="runbar">
        <button className="run" onClick={run} disabled={loading || !idea.trim()}>
          <span className="dot" />{loading ? "Searching the literature…" : "Search prior art"}
        </button>
        <span className="note">arXiv · OpenAlex · Crossref → SPECTER rank · ⌘↵ to run</span>
      </div>

      {error && <div className="center-state"><span className="err">{error}</span></div>}

      {loading && (
        <div className="center-state">
          <div className="radar"><div className="ring" /><div className="ring r2" /><div className="ring r3" /><div className="cross" /><div className="cross2" /><div className="sweep" /></div>
          scanning arXiv, OpenAlex and Crossref, snowballing citations, ranking with SPECTER…
        </div>
      )}

      {res && !loading && (
        <>
          <div className="section-head"><span className="section-num">01</span><h2>Verdict</h2>
            <span className="hint">searched {res.pool_size} candidates in {res.elapsed_s}s</span></div>
          <div className="banner">
            <div className="title"><span className="k">Prior-art assessment</span><span className="v">{res.verdict_note}</span></div>
            <div className="verdict"><VerdictPill v={res.verdict} /></div>
          </div>
          <div className="provstrip">
            {providerTotals.map(([p, n]) => <span key={p}><b>{p}</b> {n}</span>)}
            <span><b>pool</b> {res.pool_size}</span>
            <span className="hint2">check the papers below yourself — Atlas surfaces evidence, it does not decide novelty for you</span>
          </div>

          <div className="section-head"><span className="section-num">02</span><h2>How Atlas searched</h2>
            <span className="hint">idea → queries → retrieved papers · hover to trace</span></div>
          <div className="dag-card"><FindGraph nodes={res.graph.nodes} edges={res.graph.edges} /></div>

          <div className="section-head"><span className="section-num">03</span><h2>Closest prior work</h2>
            <span className="hint">{res.papers.length} ranked · SPECTER similarity</span></div>
          <div className="cards">
            {res.papers.map((p) => (
              <div className="card paper" key={p.rank}>
                <div className="ptop">
                  <span className="prank">#{p.rank}</span>
                  <a className="ptitle" href={p.url || undefined} target="_blank" rel="noreferrer">{p.title || "(untitled)"}</a>
                </div>
                <div className="pmeta">
                  <span className="src">{p.source}</span>
                  {p.published && <span>{p.published.slice(0, 10)}</span>}
                  <span className="sim">similarity {p.similarity.toFixed(3)}</span>
                  {p.cited_by > 0 && <span>▲ {p.cited_by} citations</span>}
                </div>
                {p.abstract && <p className="pabs">{p.abstract}…</p>}
              </div>
            ))}
          </div>

          <div className="section-head"><span className="section-num">04</span><h2>Execution plan</h2>
            <span className="hint">baselines grounded in the papers above · click a ⑂ branch to run first</span></div>
          {execFirst && (() => {
            const n = res.plan.nodes.find((x) => x.node_id === execFirst)!;
            return (
              <div className="execbar">
                <span className="run-mark">▶</span>
                <span>Queued to execute first: <b>{n.name}</b> — {n.action}</span>
                <button className="run small" onClick={() => execute(n.name)} disabled={execLoading}>
                  {execLoading ? "Running…" : "Execute on Atlas"}
                </button>
                <button className="ghost small" onClick={() => { setExecFirst(null); setPlanSel(null); setExec(null); }}>clear</button>
              </div>
            );
          })()}
          <div className={"dag-wrap" + (planSel ? " with-detail" : "")}>
            <div className="dag-card"><Dag nodes={res.plan.nodes} selected={planSel} executed={execFirst} onSelect={onPlanSelect} /></div>
            <PlanDetail node={res.plan.nodes.find((n) => n.node_id === planSel) ?? null} />
          </div>

          {execLoading && (
            <div className="center-state" style={{ padding: "40px 0" }}>
              <span className="spinner" />running smoke → full through Atlas's execution engine…
            </div>
          )}
          {exec && !execLoading && (() => {
            const maxY = exec.series ? Math.max(...exec.series.points.map((p) => p.y), 0.0001) : 1;
            return (
              <div className="runcard">
                <div className="rc-head">
                  <span className={"pill " + (exec.resolved === "SUPPORTED" ? "good" : exec.resolved === "REFUTED" ? "bad" : "warn")}>
                    <span className="lamp" />{exec.resolved.replace(/_/g, " ")}
                  </span>
                  <span className="rc-gates">smoke exit {exec.smoke_exit} → full exit {exec.full_exit ?? "—"}</span>
                  <span className="rc-crit">criterion <b>{exec.success_criteria}</b></span>
                </div>
                <div className="rc-headline">
                  {exec.headline.map((h, i) => (
                    <div className="rc-num" key={i}>
                      <span className="lbl">{h.label}</span>
                      <span className="val tnum">{h.value == null ? "—" : h.value}</span>
                    </div>
                  ))}
                </div>
                {exec.series && (
                  <div className="rc-series">
                    <div className="rc-slabel">{exec.series.label}</div>
                    <div className="rc-bars">
                      {exec.series.points.map((p, i) => (
                        <div className="rc-bar" key={i} title={`${p.x}: ${p.y.toFixed(4)}`}>
                          <div className="rc-track"><div className="rc-fill" style={{ height: `${Math.max(3, (p.y / maxY) * 100)}%` }} /></div>
                          <span className="rc-x">{p.x}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
                <div className="rc-note">Real run: <code>{exec.entrypoint}</code> — a codebook trained by Lloyd iteration (VQ-VAE's quantizer), metrics read from the run's JSONL and checked against the pre-registered criterion.</div>
              </div>
            );
          })()}
        </>
      )}

      {!res && !loading && !error && (
        <div className="center-state">enter a statement and Atlas will search the literature for prior work.</div>
      )}
    </>
  );
}
