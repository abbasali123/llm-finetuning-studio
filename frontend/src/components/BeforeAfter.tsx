import type { Evaluation } from "../types";
import { fmt, improved } from "../utils";

export function BeforeAfter({ evaluation }: { evaluation: Evaluation }) {
  const after = evaluation.after ?? {};
  const keys = Object.keys(after);
  if (!keys.length) return <p className="muted">No evaluation yet.</p>;
  return (
    <table className="table">
      <thead><tr><th>Metric (validation split)</th><th className="num">Before</th><th className="num">After</th><th /></tr></thead>
      <tbody>
        {keys.map((k) => {
          const b = evaluation.before?.[k];
          const better = improved(k, b, after[k]);
          return (
            <tr key={k}>
              <td>{k}</td><td className="num">{fmt(b)}</td><td className="num"><strong>{fmt(after[k])}</strong></td>
              <td>{better === null ? "" : <span className={`badge ${better ? "good" : "bad"}`}>{better ? "better" : "worse"}</span>}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
