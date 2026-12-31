import type { Metrics } from "../types";

const COLORS = ["#4f46e5", "#0f766e", "#b45309", "#be185d"];

/** Training curves drawn as plain SVG. One line per series, own colour, labelled in a legend. */
export function LossChart({ metrics, series }: { metrics: Metrics; series: string[] }) {
  const lines = series.filter((s) => metrics[s]?.length);
  if (!lines.length) return <p className="muted">No metrics recorded yet.</p>;
  const W = 560, H = 220, L = 44, R = 10, T = 10, B = 26;
  const pts = lines.flatMap((s) => metrics[s]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
  const sx = (x: number) => L + ((x - x0) / (x1 - x0)) * (W - L - R);
  const sy = (y: number) => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const ticks = [0, 0.5, 1].map((t) => y0 + t * (y1 - y0));
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Training curves: ${lines.join(", ")}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={sy(t)} y2={sy(t)} stroke="#e3e6ee" />
            <text x={L - 6} y={sy(t) + 4} textAnchor="end" fontSize="11" fill="#6b7280">{t.toFixed(2)}</text>
          </g>
        ))}
        <text x={L} y={H - 6} fontSize="11" fill="#6b7280">step {x0}</text>
        <text x={W - R} y={H - 6} fontSize="11" fill="#6b7280" textAnchor="end">step {x1}</text>
        {lines.map((s, i) => (
          <polyline key={s} fill="none" stroke={COLORS[i % COLORS.length]} strokeWidth="2" strokeLinejoin="round"
            points={metrics[s].map(([x, y]) => `${sx(x)},${sy(y)}`).join(" ")} />
        ))}
      </svg>
      <figcaption className="legend">
        {lines.map((s, i) => <span key={s}><i style={{ background: COLORS[i % COLORS.length] }} />{s}</span>)}
      </figcaption>
    </figure>
  );
}
