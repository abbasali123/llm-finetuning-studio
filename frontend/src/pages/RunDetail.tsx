import { useState } from "react";
import { api } from "../api";
import { BeforeAfter } from "../components/BeforeAfter";
import { LossChart } from "../components/LossChart";
import { StatusBadge } from "../components/StatusBadge";
import { usePolling } from "../hooks/usePolling";
import { TASK_LABEL, duration, isActive } from "../utils";

export function RunDetail({ id }: { id: number }) {
  const { data: run, refresh } = usePolling(() => api.run(id), 1500, [id]);
  const active = run ? isActive(run.status) : true;
  const { data: metrics } = usePolling(() => api.metrics(id), 2000, [id], active);
  const { data: log } = usePolling(() => api.log(id), 3000, [id], active);
  const [msg, setMsg] = useState("");
  if (!run) return <p className="muted">Loading…</p>;

  const names = Object.keys(metrics ?? {});
  const lossSeries = names.filter((n) => n.includes("loss") && (metrics?.[n]?.length ?? 0) > 1);
  const otherSeries = names.filter((n) => !n.includes("loss") && !n.startsWith("val_") && n !== "lr" && n !== "grad_norm" && (metrics?.[n]?.length ?? 0) > 1);
  const act = async (fn: () => Promise<unknown>, ok: string) => {
    try { await fn(); setMsg(ok); void refresh(); } catch (e) { setMsg(e instanceof Error ? e.message : String(e)); }
  };
  const cfg = run.config as Record<string, unknown>;
  const p = run.params;
  return (
    <div className="stack">
      <div className="between">
        <div>
          <a className="muted small" href="#/">← Experiments</a>
          <h1>#{run.id} {run.name} <StatusBadge status={run.status} /></h1>
          <p className="muted">{TASK_LABEL[run.task]} on <code>{String(cfg.base_model)}</code> · {duration(run.started_at, run.finished_at)}
            {run.total_steps > 0 && ` · step ${run.step}/${run.total_steps}`}</p>
        </div>
        <div className="row">
          {isActive(run.status) && run.status !== "cancelling" && <button className="btn" onClick={() => void act(() => api.cancel(id), "Cancelling…")}>Cancel</button>}
          {run.status === "completed" && <button className="btn primary" onClick={() => void act(() => api.register(id), "Registered. See Models.")}>Register model</button>}
        </div>
      </div>
      {msg && <p className="muted" role="status">{msg}</p>}
      {run.error && <p className="error" role="alert">{run.error}</p>}
      <div className="two">
        <section className="card stack"><h3>Loss</h3><LossChart metrics={metrics ?? {}} series={lossSeries} /></section>
        <section className="card stack"><h3>Before and after</h3><BeforeAfter evaluation={run.evaluation} /></section>
      </div>
      {otherSeries.length > 0 && <section className="card stack"><h3>Other signals</h3><LossChart metrics={metrics ?? {}} series={otherSeries} /></section>}
      <div className="two">
        <section className="card stack">
          <h3>Parameters</h3>
          <dl className="kv">
            {Object.entries(p).map(([k, v]) => <div key={k}><dt>{k.replace(/_/g, " ")}</dt><dd>{typeof v === "number" ? v.toLocaleString() : String(v)}</dd></div>)}
            <div><dt>learning rate</dt><dd>{String(cfg.learning_rate)}</dd></div>
            <div><dt>epochs</dt><dd>{String(cfg.epochs)}</dd></div>
            <div><dt>seed</dt><dd>{String(cfg.seed)}</dd></div>
          </dl>
        </section>
        <section className="card stack">
          <h3>Log</h3>
          <pre className="log" aria-label="Training log">{log?.trim() || "(empty)"}</pre>
        </section>
      </div>
      {!!run.evaluation.samples?.length && (
        <section className="card stack">
          <h3>Generations before and after</h3>
          {run.evaluation.samples.map((s, i) => (
            <div key={i} className="sample">
              <p className="small muted">Prompt</p><p>{s.prompt}</p>
              <div className="two"><div><p className="small muted">Before</p><p className="gen">{s.before || "(empty)"}</p></div>
                <div><p className="small muted">After</p><p className="gen">{s.after || "(empty)"}</p></div></div>
            </div>
          ))}
        </section>
      )}
    </div>
  );
}
