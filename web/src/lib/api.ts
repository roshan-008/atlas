import type { Bundle, ExecResult, FindResult } from "./types";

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

export const runExecute = (branch: string) =>
  req<ExecResult>("/api/execute", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ branch }),
  });

export const runReplicate = (paper: string, observed: string) =>
  req<Bundle>("/api/replicate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paper, observed }),
  });
