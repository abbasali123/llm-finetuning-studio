import { api } from "../api";
import { StatusBadge } from "../components/StatusBadge";
import { usePolling } from "../hooks/usePolling";
import { LOWER_IS_BETTER, TASK_LABEL, duration, fmt, isActive } from "../utils";
import type { Run } from "../types";

/** The one number that best summarises a finished run. */
export const headline = (r: Run): string => {
  const a = r.evaluation.after, b = r.evaluation.before;
  if (!a) return "";
  const key = ["perplexity", "reward_acc", "accuracy"].find((k) => k in a);
  if (!key) return "";
  return `${key} ${fmt(b?.[key], 2)} → ${fmt(a[key], 2)}`;
};

export function Runs({ selected, onSelect }: { selected: number[]; onSelect: (ids: number[]) => void }) {
  const { data: runs } = usePolling(() => api.runs(), 2500, []);
  const toggle = (id: number) => onSelect(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);
  return (
    <div className="stack">
      <div className="between">
        <h1>Experiments</h1>
        <div className="row">
          <a className="btn" href="#/new">New run</a>
          <a className={`btn ${selected.length < 2 ? "disabled" : ""}`} aria-disabled={selected.length < 2} href={selected.length < 2 ? undefined : "#/compare"}>
            Compare{selected.length ? ` (${selected.length})` : ""}
          </a>
        </div>
      </div>
      <section className="card">
        {!runs?.length ? <p className="muted">No runs yet. <a href="#/new">Start one</a>.</p> : (
          <table className="table">
            <thead><tr><th /><th>Run</th><th>Task</th><th>Status</th><th>Result</th><th className="num">Took</th></tr></thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.id}>
                  <td><input type="checkbox" aria-label={`Select run ${r.id}`} checked={selected.includes(r.id)} onChange={() => toggle(r.id)} /></td>
                  <td><a href={`#/runs/${r.id}`}>#{r.id} {r.name}</a></td>
                  <td>{TASK_LABEL[r.task]}</td>
                  <td><StatusBadge status={r.status} />{isActive(r.status) && r.total_steps > 0 && <span className="muted small"> {r.step}/{r.total_steps}</span>}</td>
                  <td>{headline(r)}</td>
                  <td className="num">{duration(r.started_at, r.finished_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      <p className="muted small">Lower is better for {[...LOWER_IS_BETTER].join(", ")}; higher is better for everything else.</p>
    </div>
  );
}
