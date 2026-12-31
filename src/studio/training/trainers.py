"""Per-task orchestration: build data and model, evaluate before, train, evaluate after, save."""

from __future__ import annotations

import json
from pathlib import Path

from studio.errors import TrainingError
from studio.training.config import TrainConfig
from studio.training.tracker import Tracker


def run_sklearn(
    cfg: TrainConfig, train_rows: list[dict], val_rows: list[dict], tracker: Tracker, art: Path
) -> dict:
    from studio.training.classifier import majority_baseline, train_sklearn

    if len({str(r["label"]) for r in train_rows}) < 2:
        raise TrainingError(
            "The training split has a single label; a classifier needs at least two."
        )
    before = majority_baseline(train_rows, val_rows)
    exported, train_m, val_m = train_sklearn(train_rows, val_rows, cfg.seed)
    tracker.set(total_steps=1)
    tracker.log(
        1,
        train_accuracy=train_m["accuracy"],
        val_accuracy=val_m.get("accuracy"),
        val_macro_f1=val_m.get("macro_f1"),
    )
    (art / "model.json").write_text(json.dumps(exported))

    def flat(m: dict) -> dict:
        out = {k: m[k] for k in ("accuracy", "macro_f1") if k in m}
        out.update({f"f1_{lab}": v["f1"] for lab, v in m.get("per_label", {}).items()})
        return out

    ev = {
        "before": flat(before),
        "after": flat(val_m),
        "detail": {"after": val_m, "before": before},
    }
    return {
        "evaluation": ev,
        "params": {"backend": "sklearn", "features": len(exported["vocab"]), "device": "cpu"},
    }


def run_torch(
    cfg: TrainConfig, train_rows: list[dict], val_rows: list[dict], tracker: Tracker, art: Path
) -> dict:
    import torch

    from studio.training import loop, tasks
    from studio.training.models import attach_lora, count_params, load_base, pick_device

    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    tracker.set(params={"device": str(device)})
    classify = cfg.task == "classifier"
    labels: list[str] = sorted({str(r["label"]) for r in train_rows + val_rows}) if classify else []
    if classify and len(labels) < 2:
        raise TrainingError("A classifier needs at least two labels.")
    texts = [_text(r) for r in train_rows + val_rows]
    model, tok = load_base(cfg.base_model, cfg, texts, len(labels) or None, art / "base")
    if cfg.task == "dpo" and not cfg.use_lora and cfg.quantization != "none":
        raise TrainingError("DPO without LoRA cannot be combined with quantisation.")
    if cfg.use_lora:
        model = attach_lora(model, cfg, cfg.task)
    model.to(device)
    params = {**count_params(model), "device": str(device)}
    tracker.params(
        {
            "task": cfg.task,
            "base_model": cfg.base_model,
            "lr": cfg.learning_rate,
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            **params,
        }
    )

    pad = tok.pad_token_id
    if cfg.task in ("sft", "distill"):
        tr, va = (
            tasks.tokenise_sft(train_rows, tok, cfg.max_len),
            tasks.tokenise_sft(val_rows, tok, cfg.max_len),
        )
        collate = tasks.collate_lm(pad)
        if not tr or not va:
            raise TrainingError(
                "No usable examples after tokenisation (rows may be longer than max_len)."
            )
        if cfg.task == "sft":
            loss_fn = tasks.sft_loss
        else:
            teacher, _ = load_base(cfg.teacher_model, cfg, texts, None, None, tokenizer=tok)
            tasks.check_vocab(model, teacher)
            teacher.to(device)
            loss_fn = tasks.DistillLoss(teacher, cfg.temperature, cfg.distill_alpha)
        evaluate = lambda: tasks.eval_lm(model, va, collate, device)  # noqa: E731
        prompts = [
            tasks.render_chat(r["messages"], tok)[0] for r in val_rows[: cfg.preview_prompts]
        ]
    elif cfg.task == "dpo":
        tr, va = (
            tasks.tokenise_pref(train_rows, tok, cfg.max_len),
            tasks.tokenise_pref(val_rows, tok, cfg.max_len),
        )
        collate = tasks.collate_pref(pad)
        dpo = tasks.DPOLoss(cfg.beta, model, cfg.use_lora)
        loss_fn = dpo
        evaluate = lambda: tasks.eval_pref(model, va, collate, device, cfg.beta, dpo._ref_logps)  # noqa: E731
        prompts = [tasks.render_preference(r, tok)[0] for r in val_rows[: cfg.preview_prompts]]
    else:
        ids = {lab: i for i, lab in enumerate(labels)}
        tr, va = (
            tasks.tokenise_cls(train_rows, tok, cfg.max_len, ids),
            tasks.tokenise_cls(val_rows, tok, cfg.max_len, ids),
        )
        collate = tasks.collate_cls(pad)
        loss_fn = tasks.cls_loss
        evaluate = lambda: tasks.eval_cls(model, va, collate, device, labels)  # noqa: E731
        prompts = []

    before = evaluate()
    before_gen = tasks.preview(model, tok, prompts, device) if prompts else []
    result = loop.train(model, tr, collate, loss_fn, cfg, tracker, device)
    after = evaluate()
    after_gen = tasks.preview(model, tok, prompts, device) if prompts else []
    tracker.log(
        result["steps"], **{f"val_{k}": v for k, v in after.items() if isinstance(v, int | float)}
    )

    model.save_pretrained(art / "adapter" if cfg.use_lora else art / "model")
    tok.save_pretrained(art / "adapter" if cfg.use_lora else art / "model")
    if cfg.use_lora and cfg.merge_adapter:
        model.merge_and_unload().save_pretrained(art / "merged")
        tok.save_pretrained(art / "merged")
    num = lambda m: {k: v for k, v in m.items() if isinstance(v, int | float)}  # noqa: E731
    ev = {"before": num(before), "after": num(after), "detail": {"before": before, "after": after}}
    if before_gen:
        ev["samples"] = [
            {"prompt": b["prompt"], "before": b["output"], "after": a["output"]}
            for b, a in zip(before_gen, after_gen, strict=True)
        ]
    return {"evaluation": ev, "params": params, "stopped": result["stopped"]}


def _text(row: dict) -> str:
    if "messages" in row:
        return "\n".join(m["content"] for m in row["messages"])
    if "prompt" in row:
        return f"{row['prompt']}\n{row['chosen']}\n{row['rejected']}"
    return row["text"]
