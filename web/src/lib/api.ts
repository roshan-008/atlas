import type { Bundle, ExecPreview, ExecResult, FindResult, Paper, PlanResult, Repo } from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    const b = await r.json().catch(() => ({}));
    throw new Error((b as { error?: string }).error || `request failed (${r.status})`);
  }
  return r.json() as Promise<T>;
}

export const fetchExample = () => req<{ paper: string; observed: string }>("/api/example");

export const fetchDemo = () => req<Bundle>("/api/demo");

export const runFind = (idea: string) =>
  req<FindResult>("/api/find", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ idea }),
  });

export const runExecute = (branch: string, idea: string, codeId?: string | null) =>
  req<ExecResult>("/api/execute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ branch, idea, code_id: codeId || undefined }),
  });

export const previewExecute = (branch: string, idea: string) =>
  req<ExecPreview>("/api/execute-preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ branch, idea }),
  });

export const runPlan = (idea: string, papers: Paper[], family: string) =>
  req<PlanResult>("/api/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ idea, papers: papers.map((p) => ({ title: p.title })), family }),
  });

export const runGenerate = (branch: string, idea: string, action: string) =>
  req<ExecPreview>("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ branch, idea, action }),
  });

export const searchGithub = (query: string) =>
  req<{ repos: Repo[] }>("/api/github", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });

export const runReplicate = (paper: string, observed: string) =>
  req<Bundle>("/api/replicate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paper, observed }),
  });
