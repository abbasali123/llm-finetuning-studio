"""Loading base models, including a tiny offline model for CPU smoke runs."""

from __future__ import annotations

import urllib.parse
from pathlib import Path
from typing import Any

import torch

from studio.errors import TrainingError
from studio.training.config import TrainConfig

AUTO_TARGETS = {
    "gpt2": ["c_attn"],
    "gpt_neox": ["query_key_value"],
    "llama": ["q_proj", "v_proj"],
    "mistral": ["q_proj", "v_proj"],
    "qwen2": ["q_proj", "v_proj"],
    "phi": ["q_proj", "v_proj"],
    "gemma": ["q_proj", "v_proj"],
}
FAN_IN_FAN_OUT = {"gpt2"}


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_tiny_tokenizer(texts: list[str], vocab_size: int = 512):
    """A byte-level BPE tokenizer trained locally: no network, no downloads."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )  # fmt: skip
    tok.train_from_iterator(texts or ["hello world"], trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
    )


def build_tiny_model(tokenizer, spec: str, num_labels: int | None = None):
    """``tiny://gpt2?n_embd=64&n_layer=2``. Randomly initialised: for pipeline smoke tests only."""
    from transformers import GPT2Config, GPT2ForSequenceClassification, GPT2LMHeadModel

    q = {k: int(v[0]) for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(spec).query).items()}
    cfg = GPT2Config(
        vocab_size=len(tokenizer), n_embd=q.get("n_embd", 64), n_layer=q.get("n_layer", 2),
        n_head=q.get("n_head", 2), n_positions=512, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )  # fmt: skip
    if num_labels:
        cfg.num_labels = num_labels
        return GPT2ForSequenceClassification(cfg)
    return GPT2LMHeadModel(cfg)


def load_base(
    spec: str,
    cfg: TrainConfig,
    texts: list[str],
    num_labels: int | None = None,
    base_dir: Path | None = None,
    tokenizer: Any = None,
) -> tuple[Any, Any]:
    """Return (model, tokenizer) for a spec. Tiny models are saved under ``base_dir`` so the
    exact starting point can be reloaded for the 'before' evaluation."""
    if spec.startswith("tiny://"):
        torch.manual_seed(cfg.seed)
        tok = tokenizer or build_tiny_tokenizer(texts)
        model = build_tiny_model(tok, spec, num_labels)
        steps = int(
            dict(urllib.parse.parse_qsl(urllib.parse.urlparse(spec).query)).get("pretrain_steps", 0)
        )
        if steps:
            _pretrain_tiny(model, tok, texts, steps, cfg.seed)
        if base_dir is not None:
            base_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(base_dir)
            tok.save_pretrained(base_dir)
        return model, tok

    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    tok = AutoTokenizer.from_pretrained(spec)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict[str, Any] = {}
    if cfg.quantization == "4bit":
        if not torch.cuda.is_available():
            raise TrainingError("4-bit (QLoRA) training needs a CUDA GPU; none was found.")
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise TrainingError("Install bitsandbytes for QLoRA: pip install '.[qlora]'.") from exc
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )  # fmt: skip
    if num_labels:
        model = AutoModelForSequenceClassification.from_pretrained(
            spec, num_labels=num_labels, **kwargs
        )
        model.config.pad_token_id = tok.pad_token_id
    else:
        model = AutoModelForCausalLM.from_pretrained(spec, **kwargs)
    return model, tok


def _pretrain_tiny(model, tok, texts: list[str], steps: int, seed: int) -> None:
    """Give a tiny *teacher* something to teach: a few plain language-modelling steps on the data."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    enc = [
        tok(t, return_tensors="pt", truncation=True, max_length=128)["input_ids"][0] for t in texts
    ] or []
    model.train()
    for i in range(steps):
        ids = enc[i % len(enc)].unsqueeze(0)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    model.eval()


def attach_lora(model: Any, cfg: TrainConfig, task: str) -> Any:
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    if cfg.quantization == "4bit":
        model = prepare_model_for_kbit_training(model)
    arch = getattr(model.config, "model_type", "")
    targets = cfg.lora.target_modules
    if targets == "auto":
        targets = AUTO_TARGETS.get(arch, "all-linear")
    lc = LoraConfig(
        r=cfg.lora.r, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout, target_modules=targets,
        fan_in_fan_out=arch in FAN_IN_FAN_OUT,
        task_type=TaskType.SEQ_CLS if task == "classifier" else TaskType.CAUSAL_LM,
    )  # fmt: skip
    return get_peft_model(model, lc)


def count_params(model: Any) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / max(total, 1), 3),
    }
