"""Turning dataset rows into the text a model is trained on."""

from __future__ import annotations

from typing import Any

ROLE_TAGS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def render_chat(messages: list[dict], tokenizer: Any | None = None) -> tuple[str, str]:
    """Return (prompt, completion): the prompt is everything before the final assistant turn."""
    *context, last = messages
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(context, tokenize=False, add_generation_prompt=True)
        return prompt, last["content"] + (tokenizer.eos_token or "")
    prompt = (
        "".join(f"{ROLE_TAGS[m['role']]}\n{m['content']}\n" for m in context)
        + f"{ROLE_TAGS['assistant']}\n"
    )
    return prompt, last["content"] + (getattr(tokenizer, "eos_token", None) or "")


def render_preference(row: dict, tokenizer: Any | None = None) -> tuple[str, str, str]:
    prompt, _ = render_chat(
        [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": ""}],
        tokenizer,
    )
    eos = getattr(tokenizer, "eos_token", None) or ""
    return prompt, row["chosen"] + eos, row["rejected"] + eos
