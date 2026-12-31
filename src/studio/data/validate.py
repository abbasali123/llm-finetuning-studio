"""Dataset validation: catch problems before they cost GPU hours."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field

KINDS = ("sft", "preference", "classification")
ROLES = {"system", "user", "assistant"}
PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}
MAX_CHARS = 20_000


@dataclass
class Report:
    kind: str
    n_rows: int = 0
    n_valid: int = 0
    errors: list[dict] = field(default_factory=list)  # {"line": n, "message": "..."}
    duplicates: int = 0
    length: dict = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    pii: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_valid > 0 and not self.errors

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "n_rows": self.n_rows, "n_valid": self.n_valid, "ok": self.ok,
            "errors": self.errors[:50], "n_errors": len(self.errors), "duplicates": self.duplicates,
            "length": self.length, "labels": self.labels, "pii": self.pii, "warnings": self.warnings,
        }  # fmt: skip


def parse_jsonl(text: str) -> tuple[list[tuple[int, dict]], list[dict]]:
    rows, errors = [], []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append({"line": n, "message": f"Invalid JSON: {exc.msg}"})
            continue
        if not isinstance(obj, dict):
            errors.append({"line": n, "message": "Each line must be a JSON object."})
            continue
        rows.append((n, obj))
    return rows, errors


def _text_of(kind: str, row: dict) -> str:
    if kind == "sft":
        return "\n".join(
            m.get("content", "") for m in row.get("messages", []) if isinstance(m, dict)
        )
    if kind == "preference":
        return f"{row.get('prompt', '')}\n{row.get('chosen', '')}\n{row.get('rejected', '')}"
    return str(row.get("text", ""))


def check_row(kind: str, row: dict) -> str | None:
    """Return an error message, or None when the row is valid."""
    if kind == "sft":
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            return "'messages' must be a list with at least a user and an assistant turn."
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                return f"messages[{i}] needs a role of system, user or assistant."
            if not isinstance(m.get("content"), str) or not m["content"].strip():
                return f"messages[{i}] has empty content."
        if msgs[-1]["role"] != "assistant":
            return "The last message must come from the assistant (it is the training target)."
        if not any(m["role"] == "user" for m in msgs):
            return "There is no user turn."
    elif kind == "preference":
        for k in ("prompt", "chosen", "rejected"):
            if not isinstance(row.get(k), str) or not row[k].strip():
                return f"'{k}' must be a non-empty string."
        if row["chosen"].strip() == row["rejected"].strip():
            return "'chosen' and 'rejected' are identical, so the pair carries no signal."
    elif kind == "classification":
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            return "'text' must be a non-empty string."
        if not isinstance(row.get("label"), str | int) or isinstance(row.get("label"), bool):
            return "'label' must be a string or integer."
    else:
        return f"Unknown dataset kind '{kind}'."
    if len(_text_of(kind, row)) > MAX_CHARS:
        return f"Row is longer than {MAX_CHARS} characters."
    return None


def validate(kind: str, text: str) -> tuple[Report, list[dict]]:
    """Validate JSONL text. Returns the report and the valid, de-duplicated rows."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    parsed, errors = parse_jsonl(text)
    rep = Report(kind=kind, n_rows=len(parsed) + len(errors), errors=errors)
    seen: set[str] = set()
    good: list[dict] = []
    lengths: list[int] = []
    pii: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    for n, row in parsed:
        msg = check_row(kind, row)
        if msg:
            rep.errors.append({"line": n, "message": msg})
            continue
        digest = hashlib.sha1(json.dumps(row, sort_keys=True).encode()).hexdigest()
        if digest in seen:
            rep.duplicates += 1
            continue
        seen.add(digest)
        good.append(row)
        body = _text_of(kind, row)
        lengths.append(len(body))
        for name, rx in PII.items():
            if rx.search(body):
                pii[name] += 1
        if kind == "classification":
            labels[str(row["label"])] += 1
    rep.n_valid = len(good)
    rep.pii = dict(pii)
    rep.labels = dict(labels)
    if lengths:
        s = sorted(lengths)
        rep.length = {
            "mean": round(statistics.fmean(s)),
            "p95": s[int(0.95 * (len(s) - 1))],
            "max": s[-1],
        }
    if rep.duplicates:
        rep.warnings.append(f"{rep.duplicates} duplicate row(s) were dropped.")
    if pii:
        rep.warnings.append(
            "Possible personal data found ("
            + ", ".join(f"{k}: {v}" for k, v in pii.items())
            + "). Review before training."
        )
    if kind == "classification" and labels:
        top, low = max(labels.values()), min(labels.values())
        if len(labels) < 2:
            rep.warnings.append("Only one label present; a classifier cannot learn from that.")
        elif top / max(low, 1) > 4:
            rep.warnings.append(
                f"Labels are imbalanced ({top}:{low}); consider class weights or resampling."
            )
    if 0 < rep.n_valid < 20:
        rep.warnings.append("Fewer than 20 valid rows: results will be noisy.")
    return rep, good


def split(
    rows: list[dict], val_fraction: float = 0.1, seed: int = 13
) -> tuple[list[dict], list[dict]]:
    """Deterministic split keyed on content, so a row never moves between train and validation
    when the dataset grows or is reordered."""
    train, val = [], []
    for row in rows:
        h = int(
            hashlib.sha1(f"{seed}:{json.dumps(row, sort_keys=True)}".encode()).hexdigest()[:8], 16
        )
        (val if (h % 10_000) / 10_000 < val_fraction else train).append(row)
    if not val and len(train) > 1:  # tiny datasets still need a validation row
        val.append(train.pop())
    return train, val
