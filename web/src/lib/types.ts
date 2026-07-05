export interface Comparison {
  metric: string;
  reported: number;
  observed: number;
  delta: number;
  relative_delta: number;
  confidence_interval: [number, number];
  tolerance: number;
  status: string;
  note: string;
}

export interface Deviation { metric: string; explanation: string; next_check: string; severity: string; }

export interface Hypothesis { hypothesis_id: string; hypothesis: string; motivation: string; suggested_experiment: string; }

export interface DagNode {
  node_id: string; name: string; action: string;
  depends_on: string[];
  inputs: Record<string, unknown>;
  outputs: string[];
  success_criteria: string | null;
  branch?: boolean;
}

export interface Assumption { kind: string; text: string; }
export interface Target {
  title: string; paper_id: string;
  assumptions: Assumption[];
  datasets: { name?: string; evidence?: string }[];
  metrics: { name?: string; value?: number; evidence?: string }[];
  implementation_hints: { kind: string; value: string }[];
}

export interface Report {
  target: Target;
  status: string;
  run_kind: string;
  comparisons: Comparison[];
  deviations: Deviation[];
  followup_hypotheses: Hypothesis[];
  graph: { graph_id: string; nodes: DagNode[] };
}

export interface Project {
  project_id: string; idea: string; stage: string;
  experiments: unknown[]; hypotheses: unknown[]; memory: unknown[]; artifacts: string[];
}

export interface FetchMeta {
  arxiv_id: string;
  title: string;
  abstract: string;
  authors: string[];
  published: string;
  url: string;
  pdf_url: string;
}

export interface LLMSummary {
  summary: string;
  key_ideas: string[];
  metrics: string[];
  limitations: string[];
}

export interface Bundle {
  report: Report;
  project: Project | null;
  family?: string;
  family_label?: string;
  family_plan?: { nodes: DagNode[]; branches: string[] };
  github?: Repo[];
  llm_summary?: LLMSummary;
  fetch_meta?: FetchMeta | null;
}

export interface Headline { label: string; value: number | null; }
export interface Series { label: string; points: { x: string; y: number }[]; }
export interface ExecBudget {
  cap_usd: number;
  spent_before_usd: number;
  modeled_cost_usd: number;
  runner_cost_usd?: number;
  spent_after_usd: number;
  remaining_usd: number;
  blocked: boolean;
}
export interface ExecRegistry {
  uri: string;
  experiments_sqlite: string;
  metrics_jsonl?: string;
}
export interface ExecPreview {
  branch: string;
  variant: string;
  family: string;
  family_label: string;
  entrypoint: string;
  success_criteria: string;
  estimated_cost_usd: number;
  budget_cap_usd: number;
  code: string;
  notes: string[];
  generator?: "llm" | "template";
  generator_note?: string;
  code_id?: string | null;
}
export interface ExecResult {
  branch: string; variant: string; entrypoint: string; success_criteria: string;
  family?: string; family_label?: string;
  generator?: "llm" | "template";
  code_id?: string | null;
  smoke_exit: number | null; full_exit: number | null; resolved: string;
  logs_tail?: string | null;
  headline: Headline[]; series: Series | null;
  experiment_id?: string;
  budget?: ExecBudget;
  registry?: ExecRegistry;
  project?: Project;
}

export interface Repo { name: string; url: string; stars: number; desc: string; lang: string; }

export interface PlanResult {
  planner: "llm" | "deterministic" | "draft";
  planner_note?: string;
  family: string;
  family_label: string;
  plan: { nodes: DagNode[]; branches: string[] };
}

export interface Stage { query: string; provider: string; found: number; error?: string; }
export interface Paper {
  rank: number; title: string; id: string; source: string;
  published: string | null; doi: string | null; url: string | null;
  score: number; similarity: number; cited_by: number; abstract: string;
  origin?: boolean;
}
export interface GraphNode { id: string; kind: "idea" | "query" | "paper"; label: string; score?: number; similarity?: number; cited_by?: number; origin?: boolean; }
export interface GraphEdge { from: string; to: string; }
export interface FindResult {
  idea: string; queries: string[]; elapsed_s: number; pool_size: number;
  stages: Stage[]; verdict: string; verdict_note: string;
  family: string; family_label: string;
  papers: Paper[]; github: Repo[];
  graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  plan: { nodes: DagNode[]; branches: string[] };
}
