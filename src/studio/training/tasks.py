"""Task definitions: how rows become tensors, the loss for each method, and its evaluation."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from studio.data.formats import render_chat, render_preference
from studio.errors import TrainingError

IGNORE = -100


# ----------------------------------------------------------------------------- tokenisation
def _pad(seqs: list[list[int]], value: int) -> torch.Tensor:
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs], dtype=torch.long)


def tokenise_sft(rows: list[dict], tok: Any, max_len: int) -> list[dict]:
    """Loss only on the assistant's reply: the prompt is context, not a target."""
    out = []
    for r in rows:
        prompt, completion = render_chat(r["messages"], tok)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        c = tok(completion, add_special_tokens=False)["input_ids"]
        ids = (p + c)[-max_len:]
        labels = ([IGNORE] * len(p) + c)[-max_len:]
        if any(label != IGNORE for label in labels):
            out.append(
                {
                    "ids": ids,
                    "labels": labels,
                    "prompt_len": max(0, len(p) - max(0, len(p) + len(c) - max_len)),
                }
            )
    return out


def collate_lm(pad_id: int):
    def collate(items: list[dict]) -> dict:
        ids = _pad([i["ids"] for i in items], pad_id)
        mask = _pad([[1] * len(i["ids"]) for i in items], 0)
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": _pad([i["labels"] for i in items], IGNORE),
        }

    return collate


def tokenise_pref(rows: list[dict], tok: Any, max_len: int) -> list[dict]:
    out = []
    for r in rows:
        prompt, chosen, rejected = render_preference(r, tok)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        pair = {}
        for name, text in (("c", chosen), ("r", rejected)):
            c = tok(text, add_special_tokens=False)["input_ids"]
            pair[name] = ((p + c)[-max_len:], ([IGNORE] * len(p) + c)[-max_len:])
        out.append(pair)
    return out


def collate_pref(pad_id: int):
    def collate(items: list[dict]) -> dict:
        seqs = [i["c"] for i in items] + [i["r"] for i in items]  # chosen first, then rejected
        ids = _pad([s[0] for s in seqs], pad_id)
        mask = _pad([[1] * len(s[0]) for s in seqs], 0)
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": _pad([s[1] for s in seqs], IGNORE),
            "n": len(items),
        }

    return collate


def tokenise_cls(rows: list[dict], tok: Any, max_len: int, label_ids: dict[str, int]) -> list[dict]:
    return [{"ids": tok(r["text"], add_special_tokens=False)["input_ids"][:max_len] or [tok.pad_token_id],
             "label": label_ids[str(r["label"])]} for r in rows]  # fmt: skip


def collate_cls(pad_id: int):
    def collate(items: list[dict]) -> dict:
        ids = _pad([i["ids"] for i in items], pad_id)
        mask = _pad([[1] * len(i["ids"]) for i in items], 0)
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": torch.tensor([i["label"] for i in items]),
        }

    return collate


# ----------------------------------------------------------------------------- losses
def seq_logps(model: Any, batch: dict) -> torch.Tensor:
    """Sum of log-probabilities of the labelled (completion) tokens of each sequence."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[
        :, :-1
    ]
    labels = batch["labels"][:, 1:]
    mask = labels != IGNORE
    logp = (
        torch.log_softmax(logits.float(), dim=-1)
        .gather(-1, labels.clamp(min=0).unsqueeze(-1))
        .squeeze(-1)
    )
    return (logp * mask).sum(-1)


def sft_loss(model: Any, batch: dict) -> tuple[torch.Tensor, dict]:
    out = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]
    )
    return out.loss, {}


def dpo_terms(policy_c, policy_r, ref_c, ref_r, beta: float) -> tuple[torch.Tensor, dict]:
    """Direct Preference Optimisation: -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))."""
    margin = beta * ((policy_c - ref_c) - (policy_r - ref_r))
    loss = -F.logsigmoid(margin).mean()
    return loss, {
        "reward_acc": float((margin > 0).float().mean()),
        "reward_margin": float(margin.mean()),
    }


class DPOLoss:
    """The reference model is the policy with its LoRA adapter switched off, so no second copy of the
    weights is needed. Without LoRA, a frozen copy of the starting model is kept instead."""

    def __init__(self, beta: float, model: Any, use_lora: bool):
        self.beta = beta
        self.ref = None if use_lora else copy.deepcopy(model).eval().requires_grad_(False)

    def _ref_logps(self, model: Any, batch: dict) -> torch.Tensor:
        with torch.no_grad():
            if self.ref is not None:
                return seq_logps(self.ref, batch)
            with model.disable_adapter():
                return seq_logps(model, batch)

    def __call__(self, model: Any, batch: dict) -> tuple[torch.Tensor, dict]:
        n = batch["n"]
        pol = seq_logps(model, batch)
        ref = self._ref_logps(model, batch)
        return dpo_terms(pol[:n], pol[n:], ref[:n], ref[n:], self.beta)


def distill_terms(
    student_logits, teacher_logits, labels, temperature: float, alpha: float
) -> tuple[torch.Tensor, dict]:
    """alpha * T^2 * KL(teacher || student) on the completion tokens + (1 - alpha) * cross-entropy."""
    sl, tl, lab = student_logits[:, :-1], teacher_logits[:, :-1], labels[:, 1:]
    mask = (lab != IGNORE).float()
    t = temperature
    kl = F.kl_div(
        F.log_softmax(sl.float() / t, -1), F.softmax(tl.float() / t, -1), reduction="none"
    ).sum(-1)
    kl = (kl * mask).sum() / mask.sum().clamp(min=1) * t * t
    ce = (
        F.cross_entropy(sl.float().transpose(1, 2), lab, ignore_index=IGNORE, reduction="none")
        * mask
    ).sum() / mask.sum().clamp(min=1)
    return alpha * kl + (1 - alpha) * ce, {"kd_loss": float(kl), "ce_loss": float(ce)}


class DistillLoss:
    def __init__(self, teacher: Any, temperature: float, alpha: float):
        self.teacher, self.t, self.alpha = teacher.eval().requires_grad_(False), temperature, alpha

    def __call__(self, model: Any, batch: dict) -> tuple[torch.Tensor, dict]:
        with torch.no_grad():
            tl = self.teacher(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
        sl = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        return distill_terms(sl, tl, batch["labels"], self.t, self.alpha)


def cls_loss(model: Any, batch: dict) -> tuple[torch.Tensor, dict]:
    out = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]
    )
    return out.loss, {"acc": float((out.logits.argmax(-1) == batch["labels"]).float().mean())}


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_lm(model: Any, items: list[dict], collate, device, batch_size: int = 8) -> dict:
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(items), batch_size):
        b = {k: v.to(device) for k, v in collate(items[i : i + batch_size]).items()}
        logps = seq_logps(model, b)
        total += float(-logps.sum())
        n += int((b["labels"][:, 1:] != IGNORE).sum())
    loss = total / max(n, 1)
    return {
        "val_loss": round(loss, 4),
        "perplexity": round(math.exp(min(loss, 20)), 3),
        "tokens": n,
    }


@torch.no_grad()
def eval_pref(
    model: Any, items: list[dict], collate, device, beta: float, ref_fn, batch_size: int = 8
) -> dict:
    model.eval()
    accs, margins, wins = [], [], []
    for i in range(0, len(items), batch_size):
        b = {
            k: (v.to(device) if hasattr(v, "to") else v)
            for k, v in collate(items[i : i + batch_size]).items()
        }
        n = b["n"]
        pol, ref = seq_logps(model, b), ref_fn(model, b)
        margin = beta * ((pol[:n] - ref[:n]) - (pol[n:] - ref[n:]))
        margins += margin.tolist()
        accs += (margin > 0).float().tolist()
        wins += (
            (pol[:n] > pol[n:]).float().tolist()
        )  # does the policy itself rank chosen above rejected?
    m = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0  # noqa: E731
    return {
        "reward_acc": m(accs),
        "reward_margin": m(margins),
        "preference_acc": m(wins),
        "pairs": len(accs),
    }


@torch.no_grad()
def eval_cls(
    model: Any, items: list[dict], collate, device, labels: list[str], batch_size: int = 16
) -> dict:
    model.eval()
    preds, gold = [], []
    for i in range(0, len(items), batch_size):
        b = {k: v.to(device) for k, v in collate(items[i : i + batch_size]).items()}
        preds += (
            model(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            .logits.argmax(-1)
            .tolist()
        )
        gold += b["labels"].tolist()
    return classification_metrics(gold, preds, labels)


def classification_metrics(gold: list[int], pred: list[int], labels: list[str]) -> dict:
    k = len(labels)
    cm = [[0] * k for _ in range(k)]
    for g, p in zip(gold, pred, strict=True):
        cm[g][p] += 1
    per = {}
    for i, name in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k)) - tp
        fn = sum(cm[i]) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        per[name] = {
            "precision": round(pr, 4),
            "recall": round(rc, 4),
            "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0,
            "support": sum(cm[i]),
        }
    n = max(len(gold), 1)
    return {"accuracy": round(sum(cm[i][i] for i in range(k)) / n, 4), "macro_f1": round(sum(p["f1"] for p in per.values()) / k, 4),
            "per_label": per, "confusion": cm, "labels": labels, "n": len(gold)}  # fmt: skip


@torch.no_grad()
def preview(
    model: Any, tok: Any, prompts: list[str], device, max_new_tokens: int = 40
) -> list[dict]:
    model.eval()
    out = []
    for p in prompts:
        enc = tok(p, return_tensors="pt", add_special_tokens=False).to(device)
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
        )
        out.append(
            {
                "prompt": p[-300:],
                "output": tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True),
            }
        )
    return out


def check_vocab(student: Any, teacher: Any) -> None:
    if student.config.vocab_size != teacher.config.vocab_size:
        raise TrainingError(
            f"Teacher and student vocabularies differ ({teacher.config.vocab_size} vs {student.config.vocab_size}); "
            "logit distillation needs a shared tokenizer. Use sequence-level distillation (generate data with the "
            "teacher, then run SFT) across model families."
        )
