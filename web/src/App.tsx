import { useEffect, useMemo, useState } from "react";
import type { Bundle, Comparison, DagNode, Repo } from "./lib/types";
import { fetchDemo, fetchExample, runReplicate, searchGithub } from "./lib/api";
import Dag from "./components/Dag";
import Find from "./components/Find";
import CodeRun from "./components/CodeRun";

function statusTone(s: string): "good" | "warn" | "bad" | "info" {
  const u = s.toUpperCase();
  if (u.includes("REPRODUCED") || u === "PASS") return "good";
  if (u.includes("FAIL") || u.includes("NOT_REPRODUCED") || u.includes("CONTRADICT")) return "bad";
  if (u === "OBSERVED" || u.includes("PARTIAL")) return "info";
  return "warn";
}
const Pill = ({ s }: { s: string }) => (
  <span className={"pill " + statusTone(s)}><span className="lamp" />{s.replace(/_/g, " ")}</span>
);

function MetricCallout({ c }: { c: Comparison }) {
  const half = Math.max(c.tolerance, Math.abs(c.delta), (c.confidence_interval[1] - c.confidence_interval[0]) / 2) * 1.5 || 1;
  const lo = c.reported - half, span = half * 2;
  const posOf = (v: number) => Math.max(0, Math.min(100, ((v - lo) / span) * 100));
  const tolL = posOf(c.reported - c.tolerance), tolR = posOf(c.reported + c.tolerance);
  return (
    <div className="metric">
      <div className="name">{c.metric}<Pill s={c.status} /></div>
      <div className="pair">
        <div className="num"><span className="lbl">reported</span><span className="val tnum">{c.reported}</span></div>
        <div className="arrow">→</div>
        <div className="num obs"><span className="lbl">observed</span><span className="val tnum">{c.observed}</span></div>
      </div>
      <div className="bar">
        <div className="tol" style={{ left: tolL + "%", width: Math.max(2, tolR - tolL) + "%" }} />
        <div className="mark" style={{ left: `calc(${posOf(c.reported)}% - 1.5px)`, background: "var(--navy)" }} />
        <div className="mark" style={{ left: `calc(${posOf(c.observed)}% - 1.5px)`, background: "var(--coral)" }} />
      </div>
      <div className="foot">
        <span>Δ {c.delta >= 0 ? "+" : ""}{c.delta.toFixed(3)} ({(c.relative_delta * 100).toFixed(2)}%)</span>
        <span>±{c.tolerance.toFixed(3)} · CI [{c.confidence_interval[0].toFixed(2)}, {c.confidence_interval[1].toFixed(2)}]</span>
      </div>
    </div>
  );
}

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
      {node.depends_on.length > 0 && (<><div className="nd-k">Depends on</div><div className="chiplist">{node.depends_on.map((d) => <span key={d}>{d}</span>)}</div></>)}
      {node.outputs && node.outputs.length > 0 && (<><div className="nd-k">Outputs</div><div className="chiplist">{node.outputs.map((o) => <span key={o}>{o}</span>)}</div></>)}
      {node.success_criteria && (<><div className="nd-k">Success criteria</div><div className="nd-v">{node.success_criteria}</div></>)}
      {node.branch && onExecute && (
        <button className="nd-exec-btn" onClick={onExecute}>
          <span className="dot" />Generate & execute this experiment
        </button>
      )}
    </div>
  );
}

export default function App() {
  const [paper, setPaper] = useState("");
  const [observed, setObserved] = useState("");
  const [bundle, setBundle] = useState<Bundle | null>(null);
  const [initial, setInitial] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [mode, setMode] = useState<"find" | "replicate">("find");
  const [repos, setRepos] = useState<Repo[]>([]);
  const [genNode, setGenNode] = useState<DagNode | null>(null);
  const [executedIds, setExecutedIds] = useState<string[]>([]);

  useEffect(() => {
    fetchExample().then((e) => { setPaper(e.paper); setObserved(e.observed); }).catch(() => {});
    fetchDemo()
      .then((b) => { setBundle(b); setSel(b.report.graph.nodes[0]?.node_id ?? null); })
      .catch((e) => setError(String(e.message || e)))
      .finally(() => setInitial(false));
  }, []);

  // Use repos from bundle if available, else fetch by target title
  useEffect(() => {
    if (bundle?.github && bundle.github.length > 0) {
      setRepos(bundle.github);
      return;
    }
    const title = bundle?.report?.target.title ?? "";
    if (!title) return;
    let alive = true;
    searchGithub(title.slice(0, 70))
      .then((r) => { if (alive) setRepos(r.repos); })
      .catch(() => {});
    return () => { alive = false; };
  }, [bundle]);

  const run = () => {
    if (!paper.trim()) return;
    setRunning(true); setError(null); setRepos([]); setGenNode(null); setExecutedIds([]);
    runReplicate(paper, observed)
      .then((b) => {
        setBundle(b);
        const nodes = b.family_plan?.nodes || b.report.graph.nodes;
        setSel(nodes[0]?.node_id ?? null);
      })
      .catch((e) => setError(String(e.message || e)))
      .finally(() => setRunning(false));
  };

  const report = bundle?.report ?? null;
  const nodes: DagNode[] = useMemo(() => {
    return bundle?.family_plan?.nodes || report?.graph.nodes || [];
  }, [bundle, report]);

  const selNode = useMemo(
    () => nodes.find((n) => n.node_id === sel) ?? null,
    [nodes, sel]
  );

  const startGen = (node: DagNode) => {
    setGenNode(node);
    setTimeout(() => {
      document.getElementById("replicate-code-run")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);
  };

  const secNum = (n: number) => String(n).padStart(2, "0");
  let sec = 0;

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <button className="brand" onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}>
            <span className="reticle">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="var(--coral)" strokeWidth="1.4">
                <circle cx="12" cy="12" r="9" stroke="var(--ink)" opacity="0.85" />
                <circle cx="12" cy="12" r="4" />
                <path d="M12 1v4M12 19v4M1 12h4M19 12h4" stroke="var(--ink)" opacity="0.55" />
              </svg>
            </span>
            Atlas <small>research replication</small>
          </button>
          <div className="tag"><span className="live" />evidence-grounded · deterministic</div>
        </div>
      </header>

      <main className="page">
        <section className="hero">
          <div className="eyebrow">{mode === "find" ? "Statement → literature sweep → plan → execute" : "Paper URL / Text → summary → architecture plan → code & execute"}</div>
          <h1>{mode === "find" ? "State an idea. See who got there first. Execute experiments." : "Paste any paper link or text. Replicate & verify."}</h1>
          <p>
            {mode === "find"
              ? "Describe a research idea in a sentence. Atlas searches arXiv, OpenAlex and Crossref, ranks the closest prior work with SPECTER, builds an LLM research plan, finds reference code on GitHub, and lets you execute experiments — all from one input."
              : "Paste an arXiv URL (e.g. https://arxiv.org/abs/1912.01603) or full paper text. Atlas fetches metadata, summarizes with LLM, classifies the architecture family (VAE, Transformers, RL/Dreamer), builds a tailored execution graph, and searches GitHub for reference code."}
          </p>
        </section>

        <div className="tabs">
          <button className={mode === "find" ? "on" : ""} onClick={() => setMode("find")}>Find prior art</button>
          <button className={mode === "replicate" ? "on" : ""} onClick={() => setMode("replicate")}>Replicate a paper</button>
        </div>

        {mode === "find" && <Find />}

        {mode === "replicate" && (<>
        <div className="composer">
          <div className="field">
            <label>Paper link or text (arXiv URL, e.g. https://arxiv.org/abs/1912.01603 or bare text)</label>
            <textarea rows={6} value={paper} onChange={(e) => setPaper(e.target.value)} spellCheck={false}
              placeholder="Paste an arXiv link (e.g. https://arxiv.org/abs/1912.01603 or 1912.01603) OR paper abstract text..." />
          </div>
          <div className="field">
            <label>Observed metrics (optional JSON)</label>
            <textarea rows={6} value={observed} onChange={(e) => setObserved(e.target.value)} spellCheck={false}
              placeholder='{"metrics": [{"name": "bleu", "value": 28.1}]}' />
          </div>
        </div>
        <div className="runbar">
          <button className="run" onClick={run} disabled={running || !paper.trim()}>
            <span className="dot" />{running ? "Fetching & analyzing paper…" : "Replicate paper"}
          </button>
          <button className="ghost" onClick={() => { fetchExample().then((e) => { setPaper(e.paper); setObserved(e.observed); }); }}>
            Reset to example
          </button>
          <span className="note">arXiv links supported · classifies family (RL/Dreamer, VAE, Transformers) · LLM summary</span>
        </div>

        {error && <div className="center-state"><span className="err">{error}</span></div>}

        {(initial || running) && !error && (
          <div className="center-state">
            <div className="radar"><div className="ring" /><div className="ring r2" /><div className="ring r3" /><div className="cross" /><div className="cross2" /><div className="sweep" /></div>
            {running ? "fetching paper from arXiv, running LLM summary & extracting replication graph…" : "loading…"}
          </div>
        )}

        {report && !running && (
          <>
            {/* ArXiv Metadata header card if fetched */}
            {bundle?.fetch_meta && (
              <div className="card" style={{ marginTop: 24, borderColor: "var(--coral)" }}>
                <div className="top">
                  <span className="m" style={{ color: "var(--coral-deep)" }}>arXiv #{bundle.fetch_meta.arxiv_id}</span>
                  <span className="pill info"><span className="lamp" />{bundle.fetch_meta.published}</span>
                </div>
                <h3 style={{ margin: "4px 0 8px", fontSize: 18, fontFamily: "var(--serif)" }}>{bundle.fetch_meta.title}</h3>
                {bundle.fetch_meta.authors && bundle.fetch_meta.authors.length > 0 && (
                  <p style={{ fontSize: 13, color: "var(--muted)", margin: "0 0 10px" }}>
                    Authors: {bundle.fetch_meta.authors.join(", ")}
                  </p>
                )}
                <div style={{ display: "flex", gap: 12 }}>
                  <a className="pp-open" href={bundle.fetch_meta.url} target="_blank" rel="noreferrer">arXiv Abstract ↗</a>
                  <a className="pp-open" href={bundle.fetch_meta.pdf_url} target="_blank" rel="noreferrer">PDF ↗</a>
                </div>
              </div>
            )}

            {/* LLM Paper Summary if available */}
            {bundle?.llm_summary && bundle.llm_summary.summary && (
              <div className="card" style={{ marginTop: 16 }}>
                <div className="top">
                  <span className="m" style={{ color: "var(--navy)" }}>LLM Paper Summary</span>
                  {bundle?.family_label && <span className="pill clay"><span className="lamp" />{bundle.family_label}</span>}
                </div>
                <p style={{ fontSize: 14, lineHeight: 1.5, margin: "6px 0 12px" }}>{bundle.llm_summary.summary}</p>

                {bundle.llm_summary.key_ideas && bundle.llm_summary.key_ideas.length > 0 && (
                  <div style={{ marginTop: 10 }}>
                    <div style={{ fontFamily: "var(--mono)", fontSize: 11, textTransform: "uppercase", color: "var(--muted)", marginBottom: 4 }}>Key Technical Ideas</div>
                    <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: "var(--ink-2)" }}>
                      {bundle.llm_summary.key_ideas.map((idea, i) => <li key={i}>{idea}</li>)}
                    </ul>
                  </div>
                )}

                {bundle.llm_summary.limitations && bundle.llm_summary.limitations.length > 0 && (
                  <div style={{ marginTop: 10 }}>
                    <div style={{ fontFamily: "var(--mono)", fontSize: 11, textTransform: "uppercase", color: "var(--muted)", marginBottom: 4 }}>Stated Limitations & Assumptions</div>
                    <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: "var(--ink-2)" }}>
                      {bundle.llm_summary.limitations.map((lim, i) => <li key={i}>{lim}</li>)}
                    </ul>
                  </div>
                )}
              </div>
            )}

            {/* 01 Verdict */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Verdict</h2>
              <span className="hint">{report.run_kind} run</span></div>
            <div className="banner">
              <div className="title"><span className="k">Replication target</span><span className="v">{report.target.title.replace(/\.$/, "")}</span></div>
              <div className="verdict"><Pill s={report.status} /></div>
            </div>

            {/* 02 Metric comparison */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Metric comparison</h2>
              <span className="hint">reported vs observed · engine-scored</span></div>
            <div className="metrics">{report.comparisons.map((c) => <MetricCallout key={c.metric} c={c} />)}</div>

            {/* 03 Experiment execution graph (tailored for architecture family) */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Execution plan graph</h2>
              <span className="hint">{bundle?.family_label ? `Tailored for ${bundle.family_label}` : `${nodes.length} stages`} · click a node</span></div>
            <div className={"dag-wrap" + (selNode ? " with-detail" : "")}>
              <div className="dag-card">
                <Dag vertical nodes={nodes} selected={sel} executed={executedIds} onSelect={setSel} />
              </div>
              <PlanDetail
                node={selNode}
                onExecute={selNode?.branch ? () => startGen(selNode) : undefined}
              />
            </div>

            {/* 04 Replication contract */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Replication contract</h2>
              <span className="hint">extracted from paper</span></div>
            <div className="contract">
              <div className="col"><h4>Assumptions</h4><ul>
                {report.target.assumptions.map((a, i) => <li key={i}><span className="kk">{a.kind}</span>{a.text}</li>)}
                {!report.target.assumptions.length && <li style={{ color: "var(--muted)" }}>none extracted</li>}
              </ul></div>
              <div className="col"><h4>Datasets</h4><ul>
                {report.target.datasets.map((d, i) => <li key={i}>{d.name || (d.evidence || "").slice(0, 90)}</li>)}
                {!report.target.datasets.length && <li style={{ color: "var(--muted)" }}>none extracted</li>}
              </ul></div>
              <div className="col"><h4>Implementation</h4><ul>
                {report.target.implementation_hints.map((h, i) => <li key={i}><span className="kk">{h.kind}</span>{h.value}</li>)}
                {!report.target.implementation_hints.length && <li style={{ color: "var(--muted)" }}>none extracted</li>}
              </ul></div>
            </div>

            {/* 05 Deviation analysis */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Deviation analysis</h2></div>
            <div className="cards two">
              {report.deviations.map((d, i) => (
                <div className="card" key={i}>
                  <div className="top"><span className="m">{d.metric}</span><Pill s={d.severity} /></div>
                  <p>{d.explanation}</p>
                  <div className="next">next · <b>{d.next_check}</b></div>
                </div>
              ))}
            </div>

            {/* 06 Follow-up hypotheses */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Follow-up hypotheses</h2>
              <span className="hint">where to probe next</span></div>
            <div className="cards two">
              {report.followup_hypotheses.map((h) => (
                <div className="card hyp" key={h.hypothesis_id}>
                  <div className="hid">{h.hypothesis_id}</div>
                  <h4>{h.hypothesis}</h4>
                  <p>{h.motivation}</p>
                  <div className="next">experiment · <b>{h.suggested_experiment}</b></div>
                </div>
              ))}
            </div>

            {/* 07 Reference code from GitHub */}
            {repos.length > 0 && (
              <>
                <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Reference code</h2>
                  <span className="hint">GitHub · sorted by stars</span></div>
                <div className="repos">
                  {repos.map((r) => (
                    <a className="repo" key={r.name} href={r.url} target="_blank" rel="noreferrer">
                      <div className="rp-top"><span className="rp-name">{r.name}</span><span className="rp-stars">★ {r.stars.toLocaleString()}</span></div>
                      {r.desc && <div className="rp-desc">{r.desc}</div>}
                      {r.lang && <div className="rp-lang">{r.lang}</div>}
                    </a>
                  ))}
                </div>
              </>
            )}

            {/* 08 Code the replication */}
            <div className="section-head"><span className="section-num">{secNum(++sec)}</span><h2>Code the replication</h2>
              <span className="hint">local model writes it · you approve · Atlas runs it</span></div>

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
                  <button className="run exec-btn" onClick={() => startGen(selNode)}
                    disabled={genNode?.node_id === selNode.node_id}>
                    <span className="dot" />{genNode?.node_id === selNode.node_id ? "Generating below…" : "Execute experiment"}
                  </button>
                </div>
              </div>
            )}

            {!selNode?.branch && !genNode && (
              <div className="execbar execbar-big">
                <div className="execbar-left">
                  <span className="exec-icon">▶</span>
                  <div className="exec-info">
                    <strong>Replication: {report.target.title.slice(0, 60)}</strong>
                    <span className="exec-desc">Select an experiment node or click below to generate code</span>
                  </div>
                </div>
                <div className="execbar-right">
                  <button className="run exec-btn" onClick={() => startGen(nodes.find((n) => n.branch) || nodes[0])}>
                    <span className="dot" />Generate replication code
                  </button>
                </div>
              </div>
            )}

            {genNode && (
              <div id="replicate-code-run">
                <CodeRun
                  branch={genNode.name}
                  idea={report.target.title}
                  action={genNode.action}
                  onDone={() => setExecutedIds((ids) => [...new Set([...ids, genNode.node_id])])}
                />
              </div>
            )}
          </>
        )}
        </>)}
      </main>

      <footer>
        <span>Atlas</span><span>·</span>
        <span>paper URL / text → contract → architecture graph → statistical verdict</span><span>·</span>
        {bundle?.project && <span>project {bundle.project.project_id} · stage {bundle.project.stage}</span>}
      </footer>
    </>
  );
}
