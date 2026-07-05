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
