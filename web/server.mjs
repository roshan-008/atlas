// Atlas console data service.
// Thin bridge to the real Atlas replication engine: it runs
// `python -m atlas.cli replicate` and serves the JSON artifacts. No analytics
// live here — the Python pipeline is the source of truth.

import express from "express";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, resolve, join } from "node:path";
import { existsSync, mkdtempSync, writeFileSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, "..");
const PY = existsSync(join(ROOT, ".venv/bin/python")) ? join(ROOT, ".venv/bin/python") : "python3";
const DEMO = join(ROOT, "bench/results/replication_demo");
const EXAMPLE_PAPER = join(ROOT, "examples/replication/mini_transformer.md");
const EXAMPLE_OBS = join(ROOT, "examples/replication/mini_transformer_observed.json");
const PORT = process.env.PORT || 5178;

express.json;
const app = express();
app.use(express.json({ limit: "1mb" }));

const readJSON = (p) => JSON.parse(readFileSync(p, "utf8"));

function bundle(outDir) {
  const report = readJSON(join(outDir, "replication_report.json"));
  let project = null;
  try { project = readJSON(join(outDir, "research_project.json")); } catch { /* optional */ }
  return { report, project };
}

// prefill: the bundled example paper + observed metrics
app.get("/api/example", (_req, res) => {
  try {
    res.json({
      paper: readFileSync(EXAMPLE_PAPER, "utf8"),
      observed: readFileSync(EXAMPLE_OBS, "utf8"),
    });
  } catch (e) {
    res.status(500).json({ error: String(e.message || e) });
  }
});

// the pre-generated demo run (instant, no Python spawn)
app.get("/api/demo", (_req, res) => {
  try { res.json(bundle(DEMO)); }
  catch (e) { res.status(500).json({ error: "demo artifacts missing: " + (e.message || e) }); }
});

// live run: paper (+ optional observed metrics JSON) -> real replication engine
app.post("/api/replicate", (req, res) => {
  const paper = String(req.body?.paper || "").trim();
  const observed = String(req.body?.observed || "").trim();
  if (!paper) return res.status(400).json({ error: "paper text required" });

  const work = mkdtempSync(join(tmpdir(), "atlas-"));
  const paperPath = join(work, "paper.md");
  writeFileSync(paperPath, paper);
  const args = ["-m", "atlas.cli", "replicate", paperPath, "--out-dir", work];
  if (observed) {
    const obsPath = join(work, "observed.json");
    writeFileSync(obsPath, observed);
    args.push("--observed", obsPath);
  } else {
    args.push("--proxy-run");
  }

  const proc = spawn(PY, args, { cwd: ROOT, env: { ...process.env, PYTHONPATH: "src" } });
  let err = "";
  proc.stderr.on("data", (d) => (err += d));
  proc.on("error", (e) => res.status(500).json({ error: String(e.message || e) }));
  proc.on("close", (code) => {
    try {
      if (code !== 0) throw new Error(err.trim() || `replicate exited ${code}`);
      res.json(bundle(work));
    } catch (e) {
      res.status(502).json({ error: String(e.message || e) });
    } finally {
      try { rmSync(work, { recursive: true, force: true }); } catch { /* ignore */ }
    }
  });
});

// prior-art search: research statement -> multi-provider literature sweep +
// verdict + retrieval graph (runs the LLM-free find_runner against arXiv/
// OpenAlex/Crossref). Streamed as one JSON when the sweep completes.
app.post("/api/find", (req, res) => {
  const idea = String(req.body?.idea || "").trim();
  if (!idea) return res.status(400).json({ error: "research statement required" });
  const proc = spawn(PY, [join(__dirname, "find_runner.py"), idea], {
    cwd: ROOT,
    env: { ...process.env, PYTHONPATH: "src" },
  });
  let out = "", err = "";
  proc.stdout.on("data", (d) => (out += d));
  proc.stderr.on("data", (d) => (err += d));
  proc.on("error", (e) => res.status(500).json({ error: String(e.message || e) }));
  proc.on("close", (code) => {
    try {
      if (code !== 0) throw new Error(err.trim().split("\n").pop() || `find exited ${code}`);
      res.json(JSON.parse(out));
    } catch (e) {
      res.status(502).json({ error: String(e.message || e) });
    }
  });
});

// execute a plan branch through Atlas's real Stage 7-8 engine (smoke -> full
// gates, metrics read from the run's JSONL, success criterion checked).
app.post("/api/execute", (req, res) => {
  const branch = String(req.body?.branch || "branch").slice(0, 40);
  const proc = spawn(PY, [join(__dirname, "execute_runner.py"), branch], {
    cwd: ROOT,
    env: { ...process.env, PYTHONPATH: "src" },
  });
  let out = "", err = "";
  proc.stdout.on("data", (d) => (out += d));
  proc.stderr.on("data", (d) => (err += d));
  proc.on("error", (e) => res.status(500).json({ error: String(e.message || e) }));
  proc.on("close", (code) => {
    try {
      if (code !== 0) throw new Error(err.trim().split("\n").pop() || `execute exited ${code}`);
      res.json(JSON.parse(out));
    } catch (e) {
      res.status(502).json({ error: String(e.message || e) });
    }
  });
});

app.listen(PORT, () => {
  console.log(`  atlas console service  →  http://localhost:${PORT}`);
  console.log(`  engine: ${PY} -m atlas.cli replicate  (cwd ${ROOT})`);
});


