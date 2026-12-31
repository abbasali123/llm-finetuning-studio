import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { BeforeAfter } from "./components/BeforeAfter";
import { LossChart } from "./components/LossChart";
import { duration, fmt, improved, parseRoute } from "./utils";

const config = { version: "1.0.0", auth_required: false, hub_enabled: false, mlflow: false, max_concurrent_jobs: 1, tasks: ["sft", "dpo", "distill", "classifier"] };
const report = { kind: "classification", n_rows: 110, n_valid: 108, ok: true, errors: [], n_errors: 0, duplicates: 2, length: { mean: 60 }, labels: { attack: 36, benign: 72 }, pii: {}, warnings: ["Classes are imbalanced."] };
const ds = { id: 1, name: "guardrail-prompts", kind: "classification", n_rows: 108, report, created_at: "2026-01-01T00:00:00Z" };
const sftDs = { ...ds, id: 2, name: "support-chats", kind: "sft" };
const run = {
  id: 7, name: "sft on support-chats", task: "sft", config: { base_model: "tiny://gpt2", learning_rate: 0.003, epochs: 8, seed: 13 }, dataset_id: 2,
  status: "completed", step: 40, total_steps: 40, params: { trainable_params: 4096, total_params: 170000 },
  evaluation: { before: { val_loss: 6.27, perplexity: 531 }, after: { val_loss: 6.11, perplexity: 452 }, samples: [{ prompt: "Hi", before: "xx", after: "yy" }] },
  artifact_dir: "", error: "", created_at: "2026-01-01T00:00:00Z", started_at: "2026-01-01T00:00:00Z", finished_at: "2026-01-01T00:00:20Z",
};
const model = { id: 3, name: "gate", version: 1, run_id: 9, stage: "candidate", path: "/x/model.json", card: "# card", hub_url: "", created_at: "2026-01-01T00:00:00Z", evaluation: {} };

function mockFetch(routes: Record<string, unknown>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
    const key = `${init?.method ?? "GET"} ${String(url)}`;
    if (!(key in routes)) return new Response(JSON.stringify({ detail: `no route ${key}` }), { status: 404 });
    const v = routes[key];
    return new Response(typeof v === "string" ? v : JSON.stringify(v), { status: 200 });
  });
}
const common = { "GET /api/config": config, "GET /api/datasets": [ds, sftDs] };

describe("helpers and charts", () => {
  it("parses routes and formats numbers", () => {
    expect(parseRoute("#/runs/12")).toEqual({ name: "run", id: 12 });
    expect(parseRoute("#/models").name).toBe("models");
    expect(parseRoute("#/zzz").name).toBe("runs");
    expect(fmt(0.12345)).toBe("0.123");
    expect(fmt(null)).toBe("–");
    expect(duration("2026-01-01T00:00:00Z", "2026-01-01T00:00:20Z")).toBe("20s");
  });
  it("knows which direction is better", () => {
    expect(improved("val_loss", 6, 5)).toBe(true);
    expect(improved("accuracy", 0.6, 0.5)).toBe(false);
    expect(improved("accuracy", 0.5, 0.5)).toBeNull();
  });
  it("draws one line per series with a legend", () => {
    const { container } = render(<LossChart metrics={{ train_loss: [[1, 3], [2, 2], [3, 1]], train_kd_loss: [[1, 2], [2, 1.5]] }} series={["train_loss", "train_kd_loss"]} />);
    expect(container.querySelectorAll("polyline")).toHaveLength(2);
    expect(screen.getByText("train_kd_loss")).toBeInTheDocument();
  });
  it("says when there is nothing to chart", () => {
    render(<LossChart metrics={{}} series={["train_loss"]} />);
    expect(screen.getByText(/No metrics/)).toBeInTheDocument();
  });
  it("marks metrics better or worse", () => {
    render(<BeforeAfter evaluation={{ before: { val_loss: 6, accuracy: 0.9 }, after: { val_loss: 5, accuracy: 0.8 } }} />);
    expect(screen.getAllByText("better")).toHaveLength(1);
    expect(screen.getAllByText("worse")).toHaveLength(1);
  });
});

describe("pages", () => {
  beforeEach(() => { window.location.hash = ""; localStorage.clear(); });
  afterEach(() => vi.restoreAllMocks());

  it("lists experiments with a headline result", async () => {
    mockFetch({ ...common, "GET /api/runs": [run] });
    render(<App />);
    expect(await screen.findByText(/#7 sft on support-chats/)).toBeInTheDocument();
    expect(screen.getByText(/perplexity 531.00 → 452.00/)).toBeInTheDocument();
  });

  it("shows run detail with before/after, samples and a register button", async () => {
    window.location.hash = "#/runs/7";
    const spy = mockFetch({
      ...common, "GET /api/runs/7": run, "GET /api/runs/7/metrics": { train_loss: [[1, 6.3], [2, 6.2]] }, "GET /api/runs/7/log": "epoch 1 done",
      "POST /api/runs/7/register": model,
    });
    render(<App />);
    expect(await screen.findByText("Generations before and after")).toBeInTheDocument();
    expect(screen.getAllByText("better")).toHaveLength(2);
    await userEvent.click(screen.getByRole("button", { name: "Register model" }));
    await waitFor(() => expect(spy).toHaveBeenCalledWith("/api/runs/7/register", expect.objectContaining({ method: "POST" })));
  });

  it("filters datasets by the task and starts a run", async () => {
    window.location.hash = "#/new";
    const spy = mockFetch({ ...common, "POST /api/runs": run });
    render(<App />);
    const select = await screen.findByLabelText("Dataset");
    await waitFor(() => expect(select).toHaveValue("2")); // SFT is the default task
    expect(screen.queryByText(/guardrail-prompts/)).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Start training" }));
    await waitFor(() => {
      const call = spy.mock.calls.find(([u, i]) => u === "/api/runs" && i?.method === "POST");
      expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({ dataset_id: 2, config: { task: "sft", base_model: "tiny://gpt2" } });
    });
  });

  it("explains dataset problems in the validation report", async () => {
    window.location.hash = "#/datasets";
    mockFetch({ ...common, "GET /api/datasets/1": { ...ds, preview: [{ text: "a", label: "attack" }] } });
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "guardrail-prompts" }));
    expect(await screen.findByText(/Classes are imbalanced/)).toBeInTheDocument();
    expect(screen.getByText(/2 duplicates removed/)).toBeInTheDocument();
  });

  it("promotes a model and tries the gate", async () => {
    window.location.hash = "#/models";
    const spy = mockFetch({
      ...common, "GET /api/models": [model], "POST /api/models/3/stage": { ...model, stage: "production" },
      "POST /api/models/3/try": { flagged: true, score: 0.97, label: "attack", probabilities: {} },
    });
    render(<App />);
    await userEvent.click(await screen.findByRole("button", { name: "gate v1" }));
    await userEvent.click(await screen.findByRole("button", { name: "production" }));
    await waitFor(() => expect(spy).toHaveBeenCalledWith("/api/models/3/stage", expect.objectContaining({ method: "POST" })));
    await userEvent.click(screen.getByRole("button", { name: "Classify" }));
    expect(await screen.findByText("blocked")).toBeInTheDocument();
  });

  it("asks for an API key when the server requires one", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify({ detail: "no" }), { status: 401 }));
    render(<App />);
    expect(await screen.findByText(/requires an API key/)).toBeInTheDocument();
  });
});
