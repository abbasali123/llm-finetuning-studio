"""Real (tiny, CPU) training runs through the same entry point the subprocess uses."""

import pytest
from conftest import dataset_id, wait

from studio import schemas as S
from studio.training.config import TrainConfig

pytestmark = pytest.mark.train

BASE = {
    "base_model": "tiny://gpt2",
    "device": "cpu",
    "batch_size": 8,
    "lora": {"r": 8, "alpha": 16},
}


def run(svc, kind, **cfg):
    body = S.RunIn(dataset_id=dataset_id(svc, kind), config=TrainConfig(**{**BASE, **cfg}))
    return wait(svc, svc.create_run(body).id)


def test_sft_reduces_validation_loss(service):
    row = run(service, "sft", task="sft", epochs=8, learning_rate=0.003)
    assert row.status == "completed", row.error
    ev = row.evaluation
    assert ev["after"]["val_loss"] < ev["before"]["val_loss"]
    assert row.params["trainable_params"] < row.params["total_params"] and ev["samples"]


def test_dpo_learns_the_preference(service):
    row = run(service, "preference", task="dpo", epochs=6, learning_rate=0.003)
    assert row.status == "completed", row.error
    assert row.evaluation["after"]["reward_margin"] > row.evaluation["before"]["reward_margin"]


def test_distillation_completes_and_checks_vocab(service):
    row = run(service, "sft", task="distill", teacher_model="tiny://gpt2", epochs=4,
              learning_rate=0.003)  # fmt: skip
    assert row.status == "completed", row.error
    assert "perplexity" in row.evaluation["after"]


@pytest.mark.parametrize("backend", ["sklearn", "transformer"])
def test_classifier_beats_the_majority_baseline(service, backend):
    row = run(service, "classification", task="classifier", classifier_backend=backend,
              epochs=6, learning_rate=0.003)  # fmt: skip
    assert row.status == "completed", row.error
    assert row.evaluation["after"]["accuracy"] >= row.evaluation["before"]["accuracy"]


def test_metrics_are_recorded_and_register_creates_versions(service):
    row = run(service, "classification", task="classifier", classifier_backend="sklearn")
    assert service.metrics(row.id)
    a = service.register(row.id)
    b = service.register(row.id)
    assert (a.version, b.version) == (1, 2) and a.name == b.name


def test_wrong_dataset_kind_is_rejected(service):
    from studio.errors import ValidationError

    with pytest.raises(ValidationError):
        service.create_run(
            S.RunIn(dataset_id=dataset_id(service, "sft"), config=TrainConfig(task="dpo"))
        )


def test_failed_training_is_recorded(service):
    row = run(service, "sft", task="sft", base_model="/no/such/model", epochs=1)
    assert row.status == "failed" and row.error
