"""Model card generation (Hugging Face README format) from a finished run."""

from __future__ import annotations

TASK_TEXT = {
    "sft": "supervised fine-tuning (SFT) on instruction/response conversations",
    "dpo": "Direct Preference Optimisation (DPO) on chosen/rejected pairs",
    "distill": "knowledge distillation from a larger teacher model",
    "classifier": "text classification",
}


def _table(d: dict) -> str:
    rows = [f"| {k} | {v} |" for k, v in d.items() if isinstance(v, int | float | str)]
    return "| Metric | Value |\n|---|---|\n" + "\n".join(rows) if rows else "_none recorded_"


def render_card(
    name: str, task: str, config: dict, params: dict, evaluation: dict, dataset: dict | None
) -> str:
    before, after = evaluation.get("before", {}), evaluation.get("after", {})
    keys = [k for k in after if isinstance(after[k], int | float)]
    cmp_rows = "\n".join(f"| {k} | {before.get(k, '–')} | {after[k]} |" for k in keys)
    ds = ""
    if dataset:
        ds = f"- Dataset: **{dataset['name']}** ({dataset['kind']}, {dataset['n_rows']} rows)\n"
    lines = [
        "---", "library_name: peft" if config.get("use_lora", True) and task != "classifier" else "library_name: transformers",
        f"base_model: {config.get('base_model', '')}", "tags: [llm-finetuning-studio, " + task + "]", "---", "",
        f"# {name}", "", f"This model was trained with **{TASK_TEXT.get(task, task)}** using LLM Fine-Tuning Studio.", "",
        "## Training", "", f"- Base model: `{config.get('base_model')}`", ds + f"- Method: {task}"
        + (f", LoRA r={config['lora']['r']} alpha={config['lora']['alpha']}" if config.get("use_lora", True) and task != "classifier" else ""),
        f"- Quantisation: {config.get('quantization', 'none')}",
        f"- Learning rate {config.get('learning_rate')}, {config.get('epochs')} epoch(s), batch size {config.get('batch_size')}, seed {config.get('seed')}",
    ]  # fmt: skip
    if params.get("trainable_params"):
        lines.append(
            f"- Trainable parameters: {params['trainable_params']:,} of {params['total_params']:,} ({params['trainable_pct']}%)"
        )
    lines += ["", "## Evaluation (held-out validation split)", ""]
    lines += (
        ["| Metric | Before | After |", "|---|---|---|", cmp_rows]
        if cmp_rows
        else ["_No evaluation recorded._"]
    )
    lines += ["", "## Intended use and limits", "",
              "Evaluate on your own data before relying on this model. Validation numbers come from a small "
              "held-out split of the training dataset and do not measure out-of-distribution behaviour.", ""]  # fmt: skip
    return "\n".join(lines)
