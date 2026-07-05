import { useMemo, useState } from "react";
import type { DagNode, FindResult, Paper, PlanResult, Repo } from "../lib/types";
import { runFind, runPlan } from "../lib/api";
import FindGraph from "./FindGraph";
import Dag from "./Dag";
import CodeRun from "./CodeRun";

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

/* ---- Paper detail panel (opened from graph node click OR paper card) ---- */
function PaperPanel({ paper, onClose }: { paper: Paper; onClose: () => void }) {
  return (
    <div className="paper-panel">
      <button className="pp-close" onClick={onClose} aria-label="close">×</button>
      <div className="pp-meta">
        <span className="pp-rank">#{paper.rank}</span>
        <span className="pp-src">{paper.source}</span>
        {paper.published && <span>{paper.published.slice(0, 10)}</span>}
        {paper.origin && <span className="brtag">likely origin</span>}
      </div>
      <h3 className="pp-title">{paper.title || "(untitled)"}</h3>
      <div className="pp-stats">
        <div className="pp-stat">
          <span className="pp-stat-lbl">Similarity</span>
          <span className="pp-stat-val">{paper.similarity.toFixed(3)}</span>
        </div>
        <div className="pp-stat">
          <span className="pp-stat-lbl">Score</span>
          <span className="pp-stat-val">{paper.score.toFixed(3)}</span>
        </div>
        {paper.cited_by > 0 && (
          <div className="pp-stat">
            <span className="pp-stat-lbl">Citations</span>
            <span className="pp-stat-val">▲ {paper.cited_by.toLocaleString()}</span>
          </div>
        )}
      </div>
      {paper.abstract && <p className="pp-abstract">{paper.abstract}…</p>}
      {paper.url && (
        <a className="pp-open" href={paper.url} target="_blank" rel="noreferrer">
          Open paper ↗
        </a>
      )}
    </div>
  );
}

/* ---- GitHub repo cards ---- */
function RepoCards({ repos }: { repos: Repo[] }) {
  if (!repos.length) return null;
  return (
    <div className="repos">
      {repos.map((r) => (
        <a className="repo" key={r.name} href={r.url} target="_blank" rel="noreferrer">
          <div className="rp-top"><span className="rp-name">{r.name}</span><span className="rp-stars">★ {r.stars.toLocaleString()}</span></div>
          {r.desc && <div className="rp-desc">{r.desc}</div>}
          {r.lang && <div className="rp-lang">{r.lang}</div>}
        </a>
      ))}
    </div>
  );
}

/* ---- Plan node detail sidebar ---- */
function PlanDetail({ node, onExecute }: { node: DagNode | null; onExecute?: () => void }) {
  if (!node) return null;
  return (
    <div className="node-detail">
      <div className="nd-name">
        {node.name}
        {node.branch && <span className="brtag">experiment</span>}
      </div>
      <div className="nd-id">{node.node_id}</div>
      <div className="nd-k">Action</div>
      <div className="nd-v">{node.action}</div>
      {node.depends_on.length > 0 && (
        <>
          <div className="nd-k">Depends on</div>
          <div className="chiplist">{node.depends_on.map((d) => <span key={d}>{d}</span>)}</div>
        </>
      )}
      {node.outputs.length > 0 && (
        <>
          <div className="nd-k">Produces</div>
          <div className="chiplist">{node.outputs.map((o) => <span key={o}>{o}</span>)}</div>
        </>
      )}
      {node.success_criteria && (
        <>
          <div className="nd-k">Success criteria</div>
          <div className="nd-v">{node.success_criteria}</div>
        </>
      )}
      {node.branch && onExecute && (
        <button className="nd-exec-btn" onClick={onExecute}>
          <span className="dot" />Generate & execute this experiment
        </button>
      )}
    </div>
  );
}

export default function Find() {
  const [idea, setIdea] = useState(EXAMPLE);
  const [res, setRes] = useState<FindResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [plan, setPlan] = useState<PlanResult | null>(null);
  const [planLoading, setPlanLoading] = useState(false);
  const [planSel, setPlanSel] = useState<string | null>(null);
  const [genNode, setGenNode] = useState<DagNode | null>(null);
  const [executedIds, setExecutedIds] = useState<string[]>([]);
  const [openPaper, setOpenPaper] = useState<Paper | null>(null);

  const run = () => {
    if (!idea.trim()) return;
    setLoading(true); setError(null); setRes(null); setPlan(null); setPlanSel(null);
    setGenNode(null); setOpenPaper(null); setExecutedIds([]);
    runFind(idea)
      .then((r) => {
        setRes(r);
        // the deterministic plan renders instantly as a draft…
        setPlan({ planner: "draft", family: r.family, family_label: r.family_label, plan: r.plan });
        // …while the local model writes the real plan in the background.
        setPlanLoading(true);
        runPlan(r.idea, r.papers, r.family)
          .then((p) => { setPlan(p); setPlanSel(null); setGenNode(null); })
          .catch(() => { /* draft stays; it is already labeled */ })
          .finally(() => setPlanLoading(false));
      })
      .catch((e) => setError(String(e.message || e)))
      .finally(() => setLoading(false));
  };

  const onGraphPaperClick = (paperId: string) => {
    if (!res) return;
    const rank = Number(paperId.replace(/^p/, ""));
    const p = res.papers.find((pp) => pp.rank === rank);
    if (p) setOpenPaper((cur) => (cur?.rank === p.rank ? null : p));
  };

  const onPaperCardClick = (paper: Paper) => {
    setOpenPaper((cur) => (cur?.rank === paper.rank ? null : paper));
  };

  const onPlanSelect = (id: string) => {
    setPlanSel(id);
    // don't auto-clear genNode — let user close it themselves
  };

  const startExperiment = (node: DagNode) => {
    setGenNode(node);
    // scroll to code
    setTimeout(() => {
      document.getElementById("code-run-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);
  };

  const selNode = plan?.plan.nodes.find((n) => n.node_id === planSel) ?? null;

  const providerTotals = useMemo(() => {
    const m = new Map<string, number>();
    res?.stages.forEach((s) => m.set(s.provider, (m.get(s.provider) || 0) + s.found));
    return [...m.entries()];
  }, [res]);

  const secNum = (n: number) => String(n).padStart(2, "0");
  let sec = 0;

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
        <span className="note">arXiv · OpenAlex · Crossref → SPECTER rank → LLM plan · ⌘↵ to run</span>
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
          {/* 01 — Verdict */}
          <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Verdict</h2>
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

          {/* 02 — How Atlas searched (click a paper node to open it) */}
          <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>How Atlas searched</h2>
            <span className="hint">idea → queries → papers · click a paper node to read it</span></div>
          <div className={"dag-wrap" + (openPaper ? " with-detail" : "")}>
            <div className="dag-card">
              <FindGraph nodes={res.graph.nodes} edges={res.graph.edges}
                onSelectPaper={onGraphPaperClick}
                selectedPaper={openPaper ? "p" + openPaper.rank : null} />
            </div>
            {openPaper && <PaperPanel paper={openPaper} onClose={() => setOpenPaper(null)} />}
          </div>

          {/* 03 — Closest prior work (click a card to open detail) */}
          <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Closest prior work</h2>
            <span className="hint">{res.papers.length} ranked · SPECTER similarity · click to read</span></div>
          <div className="cards">
            {res.papers.map((p) => (
              <div
                className={"card paper" + (openPaper?.rank === p.rank ? " paper-active" : "")}
                key={p.rank}
                onClick={() => onPaperCardClick(p)}
                role="button" tabIndex={0}
                onKeyDown={(e) => { if (e.key === "Enter") onPaperCardClick(p); }}
              >
                <div className="ptop">
                  <span className="prank">#{p.rank}</span>
                  <span className="ptitle">{p.title || "(untitled)"}</span>
                  {p.origin && <span className="brtag">likely origin</span>}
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

          {/* 04 — GitHub reference code */}
          {res.github.length > 0 && (
            <>
              <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Reference code</h2>
                <span className="hint">GitHub · sorted by stars</span></div>
              <RepoCards repos={res.github} />
            </>
          )}

          {/* 05 — Research plan (vertical DAG) */}
          <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Research plan</h2>
            <span className="hint">
              {plan?.planner === "llm" ? "planned via LLM engine" :
               planLoading ? "synthesizing research graph…" : plan?.family_label}
            </span></div>
          {plan && (
            <div className="planbar">
              <span className={"pill " + (plan.planner === "llm" ? "clay" : "info")}>
                <span className="lamp" />
                {plan.planner === "llm" ? "LLM research plan" :
                 plan.planner === "draft" ? "deterministic draft" : "deterministic plan"}
              </span>
              {planLoading && <span className="pb-note"><span className="spinner" /> synthesizing execution graph — interactive draft displayed below</span>}
              {plan.planner_note && !planLoading && <span className="pb-note warn-note">{plan.planner_note}</span>}
              {!planLoading && plan.planner === "llm" && <span className="pb-note">click any dashed ⑂ experiment node → then hit Execute</span>}
              {!planLoading && plan.planner !== "llm" && <span className="pb-note">click a dashed ⑂ experiment node to execute it</span>}
            </div>
          )}
          {plan && (
            <div className={"dag-wrap" + (planSel ? " with-detail" : "")}>
              <div className="dag-card">
                <Dag vertical nodes={plan.plan.nodes} selected={planSel}
                  executed={executedIds} onSelect={onPlanSelect} />
              </div>
              <PlanDetail
                node={selNode}
                onExecute={selNode?.branch ? () => startExperiment(selNode) : undefined}
              />
            </div>
          )}

          {/* Execute bar — always visible when an experiment node is selected */}
          {selNode?.branch && (
            <div className="execbar execbar-big">
              <div className="execbar-left">
                <span className="exec-icon">▶</span>
                <div className="exec-info">
                  <strong>{selNode.name}</strong>
                  <span className="exec-desc">{selNode.action}</span>
                </div>
              </div>
              <div className="execbar-right">
                {executedIds.includes(selNode.node_id) && <span className="pill good"><span className="lamp" />ran</span>}
                <button className="run exec-btn"
                  onClick={() => startExperiment(selNode)}
                  disabled={genNode?.node_id === selNode.node_id}>
                  <span className="dot" />
                  {genNode?.node_id === selNode.node_id ? "Generating below…" : "Execute experiment"}
                </button>
              </div>
            </div>
          )}

          {/* Code generation + run section */}
          {genNode && (
            <div id="code-run-section">
              <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Execute: {genNode.name}</h2>
                <span className="hint">LLM generates the code → you approve → Atlas runs it</span></div>
              <CodeRun
                branch={genNode.name}
                idea={idea}
                action={genNode.action}
                onDone={() => setExecutedIds((ids) => [...new Set([...ids, genNode.node_id])])}
              />
            </div>
          )}
        </>
      )}

      {!res && !loading && !error && (
        <div className="center-state">enter a statement and Atlas will search the literature for prior work.</div>
      )}
    </>
  );
}
