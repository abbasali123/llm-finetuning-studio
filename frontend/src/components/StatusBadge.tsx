import type { RunStatus } from "../types";

const TONE: Record<RunStatus, string> = { queued: "muted", running: "info", cancelling: "warn", completed: "good", failed: "bad", cancelled: "warn" };
export const StatusBadge = ({ status }: { status: RunStatus }) => <span className={`badge ${TONE[status]}`}>{status}</span>;
