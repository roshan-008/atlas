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

// live run: paper text or arXiv link (+ optional observed metrics JSON)
app.post("/api/replicate", (req, res) => {
  const paper = String(req.body?.paper || "").trim();
  const observed = String(req.body?.observed || "").trim();
  if (!paper) return res.status(400).json({ error: "paper text or URL required" });
  const payload = JSON.stringify({ paper, observed });
  runPy(res, [join(__dirname, "replicate_runner.py")], { input: payload, timeoutMs: 180_000, label: "replicate" });
});

// Spawn a python runner, stream stdout, reply with its JSON. `timeoutMs`
// hard-kills a wedged process (LLM endpoints run minutes; nothing runs forever).
function runPy(res, args, { input = null, timeoutMs = 60_000, label = "runner" } = {}) {
  const proc = spawn(PY, args, { cwd: ROOT, env: { ...process.env, PYTHONPATH: "src:web" } });
  let out = "", err = "", done = false;
  const killer = setTimeout(() => {
    if (!done) { proc.kill("SIGKILL"); err += `\n${label} timed out after ${timeoutMs / 1000}s`; }
  }, timeoutMs);
  if (input != null) { proc.stdin.write(input); proc.stdin.end(); }
  proc.stdout.on("data", (d) => (out += d));
  proc.stderr.on("data", (d) => (err += d));
  proc.on("error", (e) => { done = true; clearTimeout(killer); res.status(500).json({ error: String(e.message || e) }); });
  proc.on("close", (code) => {
    done = true; clearTimeout(killer);
    try {
      if (code !== 0) throw new Error(err.trim().split("\n").pop() || `${label} exited ${code}`);
      res.json(JSON.parse(out));
    } catch (e) {
      res.status(502).json({ error: String(e.message || e) });
    }
  });
}

// prior-art search: research statement -> multi-provider literature sweep +
// verdict + retrieval graph + GitHub reference code (LLM-free, fast).
app.post("/api/find", (req, res) => {
  const idea = String(req.body?.idea || "").trim();
  if (!idea) return res.status(400).json({ error: "research statement required" });
  runPy(res, [join(__dirname, "find_runner.py"), idea], { timeoutMs: 60_000, label: "find" });
});

// LLM research planning: idea + retrieved papers -> plan DAG written by the
// local model (falls back to the deterministic family plan and says so).
app.post("/api/plan", (req, res) => {
  const idea = String(req.body?.idea || "").trim();
  if (!idea) return res.status(400).json({ error: "idea required" });
  const payload = JSON.stringify({
    idea,
    papers: Array.isArray(req.body?.papers) ? req.body.papers.slice(0, 8) : [],
    family: String(req.body?.family || ""),
  });
  runPy(res, [join(__dirname, "plan_runner.py")], { input: payload, timeoutMs: 300_000, label: "plan" });
});

// LLM code generation: branch + idea + action -> real experiment code, shown
// to the user before anything runs.
app.post("/api/generate", (req, res) => {
  const branch = String(req.body?.branch || "branch").slice(0, 60);
  const idea = String(req.body?.idea || "").slice(0, 2000);
  const action = String(req.body?.action || "").slice(0, 400);
  runPy(res, [join(__dirname, "execute_runner.py"), "--generate", branch, idea, action],
    { timeoutMs: 340_000, label: "generate" });
});

// GitHub reference-code search (used by the replicate tab).
app.post("/api/github", async (req, res) => {
  const q = String(req.body?.query || "").replace(/[^\w\s.+#-]/g, " ").trim().slice(0, 80);
  if (!q) return res.json({ repos: [] });
  try {
    const r = await fetch(
      `https://api.github.com/search/repositories?q=${encodeURIComponent(q)}&sort=stars&order=desc&per_page=5`,
      { headers: { Accept: "application/vnd.github+json", "User-Agent": "atlas-console" }, signal: AbortSignal.timeout(8000) },
    );
    if (!r.ok) return res.json({ repos: [] });
    const items = (await r.json()).items ?? [];
    res.json({
      repos: items.slice(0, 5).map((it) => ({
        name: it.full_name, url: it.html_url, stars: it.stargazers_count ?? 0,
        desc: (it.description || "").slice(0, 140), lang: it.language || "",
      })),
    });
  } catch {
    res.json({ repos: [] });
  }
});

// execute a plan branch through Atlas's real Stage 7-8 engine (smoke -> full
// gates, metrics read from the run's JSONL, success criterion checked).
// With code_id, runs exactly the LLM-generated file the user previewed.
app.post("/api/execute-preview", (req, res) => {
  const branch = String(req.body?.branch || "branch").slice(0, 60);
  const idea = String(req.body?.idea || "").slice(0, 2000);
  runPy(res, [join(__dirname, "execute_runner.py"), "--preview", branch, idea],
    { timeoutMs: 30_000, label: "preview" });
});

app.post("/api/execute", (req, res) => {
  const branch = String(req.body?.branch || "branch").slice(0, 60);
  const idea = String(req.body?.idea || "").slice(0, 2000);
  const codeId = String(req.body?.code_id || "").replace(/[^a-f0-9]/g, "").slice(0, 16);
  const args = [join(__dirname, "execute_runner.py"), branch, idea];
  if (codeId) args.push("--code", codeId);
  runPy(res, args, { timeoutMs: 180_000, label: "execute" });
});

app.listen(PORT, () => {
  console.log(`  atlas console service  →  http://localhost:${PORT}`);
  console.log(`  engine: ${PY} -m atlas.cli replicate  (cwd ${ROOT})`);
});

