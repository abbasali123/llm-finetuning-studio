import { useEffect, useState } from "react";
import { api } from "../api";
import { usePolling } from "../hooks/usePolling";
import type { AppConfig, Task } from "../types";
import { TASK_LABEL } from "../utils";

const KIND: Record<Task, string> = { sft: "sft", distill: "sft", dpo: "preference", classifier: "classification" };
const BLURB: Record<Task, string> = {
  sft: "Supervised fine-tuning on chat examples. LoRA trains a small adapter instead of every weight.",
  dpo: "Direct Preference Optimisation: learn from chosen/rejected pairs, no reward model.",
  distill: "Train a small student to match a larger teacher's output distribution.",
  classifier: "A guardrail-style classifier. sklearn exports a dependency-free gate; transformer trains a sequence classifier.",
};

export function NewRun({ config }: { config: AppConfig | null }) {
  const { data: datasets } = usePolling(() => api.datasets(), 60000, []);
  const [task, setTask] = useState<Task>("sft");
  const [datasetId, setDatasetId] = useState<number | "">("");
  const [name, setName] = useState("");
  const [base, setBase] = useState("tiny://gpt2");
  const [teacher, setTeacher] = useState("tiny://gpt2");
  const [backend, setBackend] = useState("sklearn");
  const [epochs, setEpochs] = useState(3);
  const [lr, setLr] = useState(0.0002);
  const [rank, setRank] = useState(8);
  const [quant, setQuant] = useState("none");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const usable = (datasets ?? []).filter((d) => d.kind === KIND[task]);
  useEffect(() => { setDatasetId(usable[0]?.id ?? ""); }, [task, datasets]); // eslint-disable-line react-hooks/exhaustive-deps

  const submit = async () => {
    setBusy(true); setError("");
    try {
      const cfg: Record<string, unknown> = { task, base_model: base, epochs, learning_rate: lr, lora: { r: rank, alpha: rank * 2 }, quantization: quant };
      if (task === "distill") cfg.teacher_model = teacher;
      if (task === "classifier") cfg.classifier_backend = backend;
      const run = await api.startRun({ name, dataset_id: Number(datasetId), config: cfg });
      window.location.hash = `#/runs/${run.id}`;
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  };
  const generative = task !== "classifier" || backend === "transformer";
  return (
    <div className="stack narrow">
      <h1>New training run</h1>
      <section className="card stack">
        <div className="row wrap" role="group" aria-label="Task">
          {(config?.tasks ?? ["sft", "dpo", "distill", "classifier"]).map((t) => (
            <button key={t} className={task === t ? "chip on" : "chip"} onClick={() => setTask(t)}>{TASK_LABEL[t]}</button>
          ))}
        </div>
        <p className="muted small">{BLURB[task]}</p>
        <label className="field">Dataset
          <select value={datasetId} onChange={(e) => setDatasetId(Number(e.target.value))}>
            {usable.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.n_rows} rows)</option>)}
          </select>
          {!usable.length && <span className="muted small">No {KIND[task]} dataset yet. Add one under Datasets.</span>}
        </label>
        <label className="field">Run name (optional)<input value={name} onChange={(e) => setName(e.target.value)} /></label>
        {generative && (
          <label className="field">Base model
            <input value={base} onChange={(e) => setBase(e.target.value)} />
            <span className="muted small">A Hugging Face id, a local path, or tiny://gpt2 for a CPU smoke run.</span>
          </label>
        )}
        {task === "distill" && <label className="field">Teacher model<input value={teacher} onChange={(e) => setTeacher(e.target.value)} /></label>}
        {task === "classifier" && (
          <label className="field">Backend
            <select value={backend} onChange={(e) => setBackend(e.target.value)}><option value="sklearn">sklearn (TF-IDF + logistic regression)</option><option value="transformer">transformer</option></select>
          </label>
        )}
        {generative && (
          <div className="three">
            <label className="field">Epochs<input type="number" min={1} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} /></label>
            <label className="field">Learning rate<input type="number" step="any" value={lr} onChange={(e) => setLr(Number(e.target.value))} /></label>
            <label className="field">LoRA rank<input type="number" min={1} value={rank} onChange={(e) => setRank(Number(e.target.value))} /></label>
          </div>
        )}
        {generative && task !== "distill" && (
          <label className="field">Quantisation
            <select value={quant} onChange={(e) => setQuant(e.target.value)}><option value="none">none</option><option value="4bit">4-bit (QLoRA, needs CUDA)</option></select>
          </label>
        )}
        {error && <p className="error" role="alert">{error}</p>}
        <div><button className="btn primary" disabled={busy || !datasetId} onClick={() => void submit()}>{busy ? "Starting…" : "Start training"}</button></div>
      </section>
    </div>
  );
}
