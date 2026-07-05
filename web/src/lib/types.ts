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

export interface Bundle { report: Report; project: Project | null; }

export interface Headline { label: string; value: number | null; }
export interface Series { label: string; points: { x: string; y: number }[]; }
export interface ExecResult {
  branch: string; variant: string; entrypoint: string; success_criteria: string;
  smoke_exit: number; full_exit: number | null; resolved: string;
  headline: Headline[]; series: Series | null;
}

export interface Stage { query: string; provider: string; found: number; error?: string; }
export interface Paper {
  rank: number; title: string; id: string; source: string;
  published: string | null; doi: string | null; url: string | null;
  score: number; similarity: number; cited_by: number; abstract: string;
}
export interface GraphNode { id: string; kind: "idea" | "query" | "paper"; label: string; score?: number; similarity?: number; cited_by?: number; }
export interface GraphEdge { from: string; to: string; }
export interface FindResult {
  idea: string; queries: string[]; elapsed_s: number; pool_size: number;
  stages: Stage[]; verdict: string; verdict_note: string;
  papers: Paper[]; graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  plan: { nodes: DagNode[]; branches: string[] };
}
