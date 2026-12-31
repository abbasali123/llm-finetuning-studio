import pytest

from studio.errors import StudioError
from studio.hub import push_to_hub


def test_hub_dry_run_lists_files_and_refuses_empty_or_tokenless(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "w.bin").write_text("x")
    out = push_to_hub(str(tmp_path), "me/m", None, dry_run=True)
    assert out["files"] == ["a/w.bin"] and not out["uploaded"]
    with pytest.raises(StudioError):
        push_to_hub(str(tmp_path), "me/m", None, dry_run=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(StudioError):
        push_to_hub(str(empty), "me/m", None, dry_run=True)


def test_model_card_has_comparison_table():
    from studio.modelcard import render_card

    card = render_card(
        "demo", "sft", {"base_model": "x", "lora": {"r": 8, "alpha": 16}},
        {"trainable_params": 10, "total_params": 100, "trainable_pct": 10.0},
        {"before": {"val_loss": 3.0}, "after": {"val_loss": 2.0}},
        {"name": "d", "kind": "sft", "n_rows": 5},
    )  # fmt: skip
    assert "| val_loss | 3.0 | 2.0 |" in card and "LoRA r=8" in card and "10 of 100" in card
