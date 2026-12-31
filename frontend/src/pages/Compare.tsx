import { api } from "../api";
import { usePolling } from "../hooks/usePolling";
import { fmt, improved } from "../utils";

export function Compare({ ids }: { ids: number[] }) {
  const { data } = usePolling(() => (ids.length >= 2 ? api.compare(ids) : Promise.resolve(null)), 60000, [ids.join(",")]);
  if (ids.length < 2) return <div className="stack"><h1>Compare runs</h1><p className="muted">Select two or more runs on the <a href="#/">experiments</a> page.</p></div>;
  if (!data) return <p className="muted">Loading…</p>;
  return (
    <div className="stack">
      <h1>Compare runs</h1>
      <section className="card">
        <table className="table">
          <thead>
            <tr><th>Metric (after training)</th>{data.runs.map((r) => <th key={r.id} className="num"><a href={`#/runs/${r.id}`}>#{r.id}</a><br /><span className="muted small">{r.task}</span></th>)}</tr>
          </thead>
          <tbody>
            {Object.entries(data.metrics).map(([metric, cells]) => (
              <tr key={metric}>
                <td>{metric}</td>
                {data.runs.map((r) => {
                  const c = cells.find((x) => x.run === r.id);
                  const better = c ? improved(metric, c.before, c.after) : null;
                  return <td key={r.id} className="num">{c?.after == null ? "–" : <>{fmt(c.after)} {better !== null && <span className={`badge ${better ? "good" : "bad"}`}>{better ? "▲" : "▼"}</span>}</>}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">The arrow compares each run with its own starting point. Runs of different tasks measure different things.</p>
      </section>
    </div>
  );
}
