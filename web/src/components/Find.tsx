import { useMemo, useState } from "react";
import type { FindResult } from "../lib/types";
import { runFind } from "../lib/api";
import FindGraph from "./FindGraph";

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

export default function Find() {
  const [idea, setIdea] = useState(EXAMPLE);
  const [res, setRes] = useState<FindResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = () => {
    if (!idea.trim()) return;
    setLoading(true); setError(null); setRes(null);
    runFind(idea).then(setRes).catch((e) => setError(String(e.message || e))).finally(() => setLoading(false));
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
        </>
      )}

      {!res && !loading && !error && (
        <div className="center-state">enter a statement and Atlas will search the literature for prior work.</div>
      )}
    </>
  );
}
