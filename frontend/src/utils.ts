import type { RunStatus, Task } from "./types";

export type Route = { name: "runs" | "datasets" | "models" | "new" | "compare" | "run"; id?: number };
export function parseRoute(hash: string): Route {
  const n = hash.replace(/^#\/?/, "");
  const m = /^runs\/(\d+)$/.exec(n);
  if (m) return { name: "run", id: Number(m[1]) };
  return { name: (["datasets", "models", "new", "compare"].includes(n) ? n : "runs") as Route["name"] };
}
export const TASK_LABEL: Record<Task, string> = { sft: "SFT (LoRA)", dpo: "DPO", distill: "Distillation", classifier: "Classifier" };
export const isActive = (s: RunStatus): boolean => s === "queued" || s === "running" || s === "cancelling";
export const fmt = (x: number | null | undefined, d = 3): string =>
  x == null ? "–" : Math.abs(x) >= 1000 ? Math.round(x).toLocaleString() : x.toFixed(d);
/** For these metrics smaller is better. */
export const LOWER_IS_BETTER = new Set(["val_loss", "perplexity", "loss"]);
export const improved = (metric: string, before?: number, after?: number): boolean | null =>
  before == null || after == null || before === after ? null : LOWER_IS_BETTER.has(metric) ? after < before : after > before;
export const duration = (a: string | null, b: string | null): string => {
  if (!a || !b) return "–";
  const s = Math.max(0, (new Date(b).getTime() - new Date(a).getTime()) / 1000);
  return s < 90 ? `${s.toFixed(0)}s` : `${(s / 60).toFixed(1)}m`;
};
export const pct = (x: number | null | undefined): string => (x == null ? "–" : `${Math.round(x * 100)}%`);
