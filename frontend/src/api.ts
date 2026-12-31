import type { AppConfig, Compare, Dataset, DatasetDetail, GateResult, Metrics, Model, PushResult, Run, Stage } from "./types";

const KEY = "studio.apiKey";
export const getApiKey = (): string => localStorage.getItem(KEY) ?? "";
export const setApiKey = (v: string): void => {
  if (v) localStorage.setItem(KEY, v);
  else localStorage.removeItem(KEY);
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  const res = await fetch(`/api${path}`, { ...init, headers: { ...headers, ...init.headers } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}
async function text(path: string): Promise<string> {
  const key = getApiKey();
  const res = await fetch(`/api${path}`, { headers: key ? { "X-API-Key": key } : {} });
  if (!res.ok) throw new ApiError(res.status, res.statusText);
  return res.text();
}
const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export interface RunRequest { name: string; dataset_id: number; config: Record<string, unknown> }

export const api = {
  config: () => request<AppConfig>("/config"),
  datasets: () => request<Dataset[]>("/datasets"),
  dataset: (id: number) => request<DatasetDetail>(`/datasets/${id}`),
  addDataset: (b: { name: string; kind: string; content: string }) => post<Dataset>("/datasets", b),
  deleteDataset: (id: number) => request<void>(`/datasets/${id}`, { method: "DELETE" }),
  runs: () => request<Run[]>("/runs"),
  run: (id: number) => request<Run>(`/runs/${id}`),
  metrics: (id: number) => request<Metrics>(`/runs/${id}/metrics`),
  log: (id: number) => text(`/runs/${id}/log`),
  startRun: (b: RunRequest) => post<Run>("/runs", b),
  cancel: (id: number) => post<Run>(`/runs/${id}/cancel`),
  compare: (ids: number[]) => request<Compare>(`/runs/compare?${ids.map((i) => `ids=${i}`).join("&")}`),
  register: (id: number, name = "") => post<Model>(`/runs/${id}/register`, { name }),
  models: () => request<Model[]>("/models"),
  setStage: (id: number, stage: Stage) => post<Model>(`/models/${id}/stage`, { stage }),
  push: (id: number, repo_id: string, dry_run: boolean) => post<PushResult>(`/models/${id}/push`, { repo_id, dry_run }),
  tryModel: (id: number, text: string) => post<GateResult>(`/models/${id}/try`, { text }),
};
