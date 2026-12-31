import { useState } from "react";
import { api } from "../api";
import { Bar } from "../components/Bar";
import { usePolling } from "../hooks/usePolling";
import type { Dataset } from "../types";

const KINDS = [["sft", "SFT (messages)"], ["preference", "Preference (prompt/chosen/rejected)"], ["classification", "Classification (text/label)"]] as const;

function ReportView({ d }: { d: Dataset }) {
  const r = d.report;
  const labels = Object.entries(r.labels ?? {});
  const total = labels.reduce((a, [, n]) => a + n, 0) || 1;
  return (
    <div className="stack">
      <p><strong>{r.n_valid}</strong> valid of {r.n_rows} rows · {r.duplicates} duplicate{r.duplicates === 1 ? "" : "s"} removed{r.length?.mean != null && ` · mean length ${Math.round(r.length.mean)} chars`}</p>
      {labels.map(([l, n]) => <Bar key={l} label={l} value={n / total} note={`${n}`} />)}
      {r.warnings.map((w) => <p key={w} className="warnline">⚠ {w}</p>)}
      {r.errors.slice(0, 5).map((e) => <p key={e.line} className="error">Line {e.line}: {e.message}</p>)}
    </div>
  );
}

export function Datasets() {
  const { data: datasets, refresh } = usePolling(() => api.datasets(), 30000, []);
  const [open, setOpen] = useState<number | null>(null);
  const [name, setName] = useState("");
  const [kind, setKind] = useState<string>("sft");
  const [content, setContent] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const { data: detail } = usePolling(() => (open ? api.dataset(open) : Promise.resolve(null)), 60000, [open]);

  const add = async () => {
    setBusy(true); setError("");
    try { const d = await api.addDataset({ name, kind, content }); setName(""); setContent(""); await refresh(); setOpen(d.id); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  };
  return (
    <div className="stack">
      <h1>Datasets</h1>
      <div className="two">
        <section className="card">
          <h3>Uploaded</h3>
          <table className="table">
            <thead><tr><th>Name</th><th>Kind</th><th className="num">Rows</th></tr></thead>
            <tbody>
              {(datasets ?? []).map((d) => (
                <tr key={d.id} className={open === d.id ? "sel" : ""}>
                  <td><button className="link" onClick={() => setOpen(d.id)}>{d.name}</button></td>
                  <td>{d.kind}</td><td className="num">{d.n_rows}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        <section className="card stack">
          <h3>Add a dataset</h3>
          <label className="field">Name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
          <label className="field">Format
            <select value={kind} onChange={(e) => setKind(e.target.value)}>{KINDS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select>
          </label>
          <label className="field">JSONL, one example per line<textarea rows={6} value={content} onChange={(e) => setContent(e.target.value)} /></label>
          {error && <p className="error" role="alert">{error}</p>}
          <div><button className="btn primary" disabled={busy || name.length < 2 || !content.trim()} onClick={() => void add()}>{busy ? "Validating…" : "Validate and add"}</button></div>
        </section>
      </div>
      {detail && (
        <section className="card stack">
          <h3>{detail.name}: validation report</h3>
          <ReportView d={detail} />
          <h4>First rows</h4>
          <pre className="log">{detail.preview.map((r) => JSON.stringify(r)).join("\n")}</pre>
        </section>
      )}
    </div>
  );
}
