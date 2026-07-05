import { useEffect, useState } from "react";
import type { ExecPreview, ExecResult } from "../lib/types";
import { runExecute, runGenerate } from "../lib/api";

/** Generate → approve → run → result, for one experiment node.
 *  The LLM engine synthesizes the code; nothing executes until the user approves
 *  exactly the code shown. Falls back to the deterministic template (labeled)
 *  when the model is unavailable or its code fails the safety gate. */
export default function CodeRun({
  branch, idea, action, onDone,
}: {
  branch: string; idea: string; action: string; onDone?: (r: ExecResult) => void;
}) {
  const [gen, setGen] = useState<ExecPreview | null>(null);
  const [genLoading, setGenLoading] = useState(true);
  const [exec, setExec] = useState<ExecResult | null>(null);
  const [execLoading, setExecLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setGen(null); setExec(null); setError(null); setGenLoading(true);
    runGenerate(branch, idea, action)
      .then((g) => { if (alive) setGen(g); })
      .catch((e) => { if (alive) setError(String(e.message || e)); })
      .finally(() => { if (alive) setGenLoading(false); });
    return () => { alive = false; };
  }, [branch, idea, action]);

  const run = () => {
    if (!gen) return;
    setExecLoading(true); setExec(null); setError(null);
    runExecute(gen.branch, idea, gen.code_id)
      .then((r) => { setExec(r); onDone?.(r); })
      .catch((e) => setError(String(e.message || e)))
      .finally(() => setExecLoading(false));
  };

  return (
    <>
      {genLoading && (
        <div className="center-state" style={{ padding: "36px 0" }}>
          <span className="spinner" />
          synthesizing experiment code via LLM engine…
        </div>
      )}
      {error && <div className="center-state" style={{ padding: "24px 0" }}><span className="err">{error}</span></div>}

      {gen && !genLoading && (
        <div className="preview-card">
          <div className="pv-head">
            <span className={"pill " + (gen.generator === "llm" ? "clay" : "info")}>
              <span className="lamp" />{gen.generator === "llm" ? "LLM code synthesis" : "deterministic template"}
            </span>
            <span className="pv-crit">criterion <b>{gen.success_criteria}</b></span>
            <span className="pv-cost">est. ${gen.estimated_cost_usd.toFixed(2)} / ${gen.budget_cap_usd.toFixed(2)} cap</span>
          </div>
          {gen.generator_note && <div className="pv-note" style={{ color: "var(--warn)" }}>{gen.generator_note}</div>}
          <div className="pv-note">
            Experiment for <b>{gen.family_label}</b> · branch <b>{gen.branch}</b>. Read the code — the run executes exactly this file.
          </div>
          <pre className="pv-code"><code>{gen.code}</code></pre>
          <ul className="pv-notes">{gen.notes.map((nt, i) => <li key={i}>{nt}</li>)}</ul>
          <div className="pv-actions">
            <button className="run" onClick={run} disabled={execLoading}>
              <span className="dot" />{execLoading ? "Running smoke → full…" : "Approve & run this code"}
            </button>
          </div>
        </div>
      )}

      {execLoading && (
        <div className="center-state" style={{ padding: "32px 0" }}>
          <span className="spinner" />running smoke → full through Atlas's execution engine…
        </div>
      )}

      {exec && !execLoading && (() => {
        const maxY = exec.series ? Math.max(...exec.series.points.map((p) => p.y), 0.0001) : 1;
        const blocked = exec.resolved === "BLOCKED_AT_SMOKE";
        return (
          <div className="runcard">
            <div className="rc-head">
              <span className={"pill " + (exec.resolved === "SUPPORTED" ? "good" : exec.resolved === "REFUTED" ? "bad" : "warn")}>
                <span className="lamp" />{exec.resolved.replace(/_/g, " ")}
              </span>
              {exec.generator && (
                <span className={"pill " + (exec.generator === "llm" ? "clay" : "info")}>
                  <span className="lamp" />{exec.generator === "llm" ? "LLM code" : "template"}
                </span>
              )}
              <span className="rc-gates">smoke exit {exec.smoke_exit ?? "—"} → full exit {exec.full_exit ?? "—"}</span>
              <span className="rc-crit">criterion <b>{exec.success_criteria}</b></span>
            </div>
            {blocked && exec.logs_tail && (
              <div className="rc-logs">
                <div className="rc-slabel">the generated code failed its smoke run — last output:</div>
                <pre>{exec.logs_tail}</pre>
              </div>
            )}
            <div className="rc-headline">
              {exec.headline.map((h, i) => (
                <div className="rc-num" key={i}>
                  <span className="lbl">{h.label}</span>
                  <span className="val tnum">{h.value == null ? "—" : h.value}</span>
                </div>
              ))}
            </div>
            {exec.budget && (
              <div className="rc-ledger">
                <div><span>experiment</span><b>{exec.experiment_id ?? "—"}</b></div>
                <div><span>project</span><b>{exec.project?.project_id ?? "—"}</b></div>
                <div><span>budget</span><b>${exec.budget.spent_after_usd.toFixed(2)} / ${exec.budget.cap_usd.toFixed(2)}</b></div>
                <div><span>remaining</span><b>${exec.budget.remaining_usd.toFixed(2)}</b></div>
                <div><span>registry</span><b>{exec.registry ? "SQLite + JSONL" : "—"}</b></div>
              </div>
            )}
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
            <div className="rc-note">
              Real run: <code>{exec.entrypoint}</code> — {exec.generator === "llm" ? "the model-written code you approved above" : "the deterministic template"},
              executed smoke → full, metrics read from the run's JSONL and checked against the pre-registered criterion.
            </div>
          </div>
        );
      })()}
    </>
  );
}
