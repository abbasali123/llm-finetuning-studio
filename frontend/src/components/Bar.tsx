import { pct } from "../utils";

/** A labelled horizontal bar for a 0..1 value. ``invert`` marks lower-is-better values. */
export function Bar({ label, value, invert = false, note }: { label: string; value: number | null | undefined; invert?: boolean; note?: string }) {
  const v = value ?? 0;
  const good = invert ? v <= 0.2 : v >= 0.8;
  const bad = invert ? v >= 0.5 : v < 0.5;
  const tone = good ? "good" : bad ? "bad" : "warn";
  return (
    <div className="bar" role="group" aria-label={`${label} ${pct(value)}`}>
      <span className="bar-label">{label}</span>
      <span className="bar-track"><span className={`bar-fill ${tone}`} style={{ width: `${Math.round(v * 100)}%` }} /></span>
      <span className="bar-num">{pct(value)}</span>
      {note && <span className="muted small bar-note">{note}</span>}
    </div>
  );
}
