export type Task = "sft" | "dpo" | "distill" | "classifier";
export type RunStatus = "queued" | "running" | "cancelling" | "completed" | "failed" | "cancelled";
export type Stage = "candidate" | "staging" | "production" | "archived";

export interface AppConfig {
  version: string; auth_required: boolean; hub_enabled: boolean; mlflow: boolean;
  max_concurrent_jobs: number; tasks: Task[];
}
export interface Report {
  kind: string; n_rows: number; n_valid: number; ok: boolean; errors: { line: number; message: string }[];
  n_errors: number; duplicates: number; length: Record<string, number>; labels: Record<string, number>;
  pii: Record<string, number>; warnings: string[];
}
export interface Dataset { id: number; name: string; kind: "sft" | "preference" | "classification"; n_rows: number; report: Report; created_at: string }
export interface DatasetDetail extends Dataset { preview: Record<string, unknown>[] }
export interface Sample { prompt: string; before: string; after: string }
export interface Evaluation { before?: Record<string, number>; after?: Record<string, number>; samples?: Sample[] }
export interface Run {
  id: number; name: string; task: Task; config: Record<string, unknown>; dataset_id: number | null;
  status: RunStatus; step: number; total_steps: number; params: Record<string, number | string>;
  evaluation: Evaluation; artifact_dir: string; error: string; created_at: string;
  started_at: string | null; finished_at: string | null;
}
export type Metrics = Record<string, [number, number][]>;
export interface Model {
  id: number; name: string; version: number; run_id: number | null; stage: Stage; path: string; card: string;
  hub_url: string; created_at: string; evaluation: Evaluation;
}
export interface Compare {
  runs: { id: number; name: string; task: Task; status: RunStatus }[];
  metrics: Record<string, { run: number; before?: number; after?: number }[]>;
}
export interface GateResult { flagged: boolean; score: number; label: string; probabilities: Record<string, number> }
export interface PushResult { repo_id: string; files: string[]; url: string; uploaded: boolean }
