import json

from studio.cli import main


def test_validate_command(tmp_path, capsys):
    f = tmp_path / "d.jsonl"
    f.write_text(
        "\n".join(
            json.dumps({"text": f"sample {i}", "label": "a" if i % 2 else "b"}) for i in range(30)
        )
    )
    assert main(["validate", str(f), "--kind", "classification"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    f.write_text("garbage")
    assert main(["validate", str(f), "--kind", "classification"]) == 1


def test_seed_and_train_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/c.db")
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("UPLOADS_DIR", str(tmp_path / "up"))
    monkeypatch.setenv("AUTO_CREATE_TABLES", "true")
    from studio.config import get_settings

    get_settings.cache_clear()
    assert main(["seed"]) == 0
    cfg = tmp_path / "c.yaml"
    cfg.write_text("task: classifier\nclassifier_backend: sklearn\n")
    from studio.factory import build_service

    svc = build_service(get_settings())
    did = next(d.id for d in svc.list_datasets() if d.kind == "classification")
    assert main(["train", str(cfg), "--dataset", str(did)]) == 0
    assert "completed" in capsys.readouterr().out
    get_settings.cache_clear()
