from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class LoraSettings(BaseModel):
    r: int = Field(8, ge=1, le=256)
    alpha: int = Field(16, ge=1, le=512)
    dropout: float = Field(0.05, ge=0, lt=1)
    target_modules: list[str] | Literal["auto"] = "auto"


class TrainConfig(BaseModel):
    """Everything needed to reproduce a run. Stored verbatim with the run."""

    task: Literal["sft", "dpo", "distill", "classifier"]
    base_model: str = (
        "tiny://gpt2"  # a Hugging Face id, a local path, or tiny://gpt2 for CPU smoke runs
    )
    teacher_model: str | None = None  # distillation only
    classifier_backend: Literal["sklearn", "transformer"] = "sklearn"
    quantization: Literal["none", "4bit"] = "none"  # 4bit = QLoRA (needs bitsandbytes + CUDA)
    lora: LoraSettings = LoraSettings()
    use_lora: bool = True

    epochs: int = Field(1, ge=1, le=100)
    max_steps: int | None = Field(None, ge=1)
    batch_size: int = Field(4, ge=1, le=512)
    grad_accum: int = Field(1, ge=1, le=256)
    learning_rate: float = Field(2e-4, gt=0, le=1)
    weight_decay: float = Field(0.0, ge=0, le=1)
    warmup_ratio: float = Field(0.05, ge=0, le=0.5)
    max_len: int = Field(256, ge=16, le=32768)
    seed: int = 13
    val_fraction: float = Field(0.1, gt=0, lt=0.5)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"

    beta: float = Field(0.1, gt=0, le=10)  # DPO: strength of the pull toward the reference model
    temperature: float = Field(2.0, gt=0, le=20)  # distillation softening
    distill_alpha: float = Field(0.5, ge=0, le=1)  # weight of the teacher signal vs the hard labels

    preview_prompts: int = Field(
        3, ge=0, le=10
    )  # generations shown before/after (generative tasks)
    merge_adapter: bool = False

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        if self.task == "distill" and not self.teacher_model:
            raise ValueError("distillation needs a teacher_model")
        if self.quantization == "4bit" and not self.use_lora:
            raise ValueError("4-bit training requires LoRA (QLoRA)")
        return self

    @property
    def dataset_kind(self) -> str:
        return {
            "sft": "sft",
            "distill": "sft",
            "dpo": "preference",
            "classifier": "classification",
        }[self.task]
