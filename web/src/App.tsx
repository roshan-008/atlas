import { useEffect, useMemo, useState } from "react";
import type { Bundle, Comparison, DagNode } from "./lib/types";
import { fetchDemo, fetchExample, runReplicate } from "./lib/api";
import Dag from "./components/Dag";
import Find from "./components/Find";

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

function NodeDetail({ node }: { node: DagNode | null }) {
  if (!node) return null;
  return (
    <div className="node-detail">
      <div className="nd-name">{node.name}</div>
      <div className="nd-id">{node.node_id}</div>
      <div className="nd-k">Action</div>
      <div className="nd-v">{node.action}</div>
      {node.depends_on.length > 0 && (<><div className="nd-k">Depends on</div><div className="chiplist">{node.depends_on.map((d) => <span key={d}>{d}</span>)}</div></>)}
      {node.outputs.length > 0 && (<><div className="nd-k">Outputs</div><div className="chiplist">{node.outputs.map((o) => <span key={o}>{o}</span>)}</div></>)}
      {node.success_criteria && (<><div className="nd-k">Success criteria</div><div className="nd-v">{node.success_criteria}</div></>)}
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

  useEffect(() => {
    fetchExample().then((e) => { setPaper(e.paper); setObserved(e.observed); }).catch(() => {});
    fetchDemo()
      .then((b) => { setBundle(b); setSel(b.report.graph.nodes[0]?.node_id ?? null); })
      .catch((e) => setError(String(e.message || e)))
      .finally(() => setInitial(false));
  }, []);

  const run = () => {
    setRunning(true); setError(null);
    runReplicate(paper, observed)
      .then((b) => { setBundle(b); setSel(b.report.graph.nodes[0]?.node_id ?? null); })
      .catch((e) => setError(String(e.message || e)))
      .finally(() => setRunning(false));
  };

  const report = bundle?.report ?? null;
  const selNode = useMemo(
    () => report?.graph.nodes.find((n) => n.node_id === sel) ?? null,
    [report, sel]
  );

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
          <div className="eyebrow">{mode === "find" ? "Statement → literature sweep → verdict" : "Paper → contract → experiment graph → verdict"}</div>
          <h1>{mode === "find" ? "State an idea. See who got there first." : "Replicate a result, and see exactly where it holds."}</h1>
          <p>
            {mode === "find"
              ? "Describe a research idea in a sentence. Atlas searches arXiv, OpenAlex and Crossref, ranks the closest prior work with SPECTER, shows how it searched, and gives a grounded prior-art verdict for you to check."
              : "Atlas turns a paper into an executable replication contract, runs it through a deterministic experiment graph, and compares observed metrics against what was reported — with tolerances, confidence intervals, deviation analysis and follow-up hypotheses."}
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
            <label>Paper (abstract / methods / reported results)</label>
            <textarea rows={9} value={paper} onChange={(e) => setPaper(e.target.value)} spellCheck={false} />
          </div>
          <div className="field">
            <label>Observed metrics (optional JSON)</label>
            <textarea rows={9} value={observed} onChange={(e) => setObserved(e.target.value)} spellCheck={false} />
          </div>
        </div>
        <div className="runbar">
          <button className="run" onClick={run} disabled={running || !paper.trim()}>
            <span className="dot" />{running ? "Replicating…" : "Run replication"}
          </button>
          <button className="ghost" onClick={() => { fetchExample().then((e) => { setPaper(e.paper); setObserved(e.observed); }); }}>
            Reset to example
          </button>
          <span className="note">runs the real <code>atlas replicate</code> engine · leave metrics blank for a proxy run</span>
        </div>

        {error && <div className="center-state"><span className="err">{error}</span></div>}

        {(initial || running) && !error && (
          <div className="center-state">
            <div className="radar"><div className="ring" /><div className="ring r2" /><div className="ring r3" /><div className="cross" /><div className="cross2" /><div className="sweep" /></div>
            {running ? "running the replication engine…" : "loading…"}
          </div>
        )}

        {report && !running && (
          <>
            <div className="section-head"><span className="section-num">01</span><h2>Verdict</h2>
              <span className="hint">{report.run_kind} run</span></div>
            <div className="banner">
              <div className="title"><span className="k">Replication target</span><span className="v">{report.target.title.replace(/\.$/, "")}</span></div>
              <div className="verdict"><Pill s={report.status} /></div>
            </div>

            <div className="section-head"><span className="section-num">02</span><h2>Metric comparison</h2>
              <span className="hint">reported vs observed · engine-scored</span></div>
            <div className="metrics">{report.comparisons.map((c) => <MetricCallout key={c.metric} c={c} />)}</div>

            <div className="section-head"><span className="section-num">03</span><h2>Experiment graph</h2>
              <span className="hint">{report.graph.nodes.length} stages · click a node</span></div>
            <div className={"dag-wrap" + (selNode ? " with-detail" : "")}>
              <div className="dag-card"><Dag nodes={report.graph.nodes} selected={sel} onSelect={setSel} /></div>
              <NodeDetail node={selNode} />
            </div>

            <div className="section-head"><span className="section-num">04</span><h2>Replication contract</h2>
              <span className="hint">extracted from the paper</span></div>
            <div className="contract">
              <div className="col"><h4>Assumptions</h4><ul>
                {report.target.assumptions.map((a, i) => <li key={i}><span className="kk">{a.kind}</span>{a.text}</li>)}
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

            <div className="section-head"><span className="section-num">05</span><h2>Deviation analysis</h2></div>
            <div className="cards two">
              {report.deviations.map((d, i) => (
                <div className="card" key={i}>
                  <div className="top"><span className="m">{d.metric}</span><Pill s={d.severity} /></div>
                  <p>{d.explanation}</p>
                  <div className="next">next · <b>{d.next_check}</b></div>
                </div>
              ))}
            </div>

            <div className="section-head"><span className="section-num">06</span><h2>Follow-up hypotheses</h2>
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
          </>
        )}
        </>)}
      </main>

      <footer>
        <span>Atlas</span><span>·</span>
        <span>paper → contract → experiment graph → statistical verdict</span><span>·</span>
        {bundle?.project && <span>project {bundle.project.project_id} · stage {bundle.project.stage}</span>}
      </footer>
    </>
  );
}
