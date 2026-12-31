"""Pushing a registered model to the Hugging Face Hub. ``dry_run`` shows what would be uploaded."""

from __future__ import annotations

from pathlib import Path

from studio.errors import StudioError


def push_to_hub(
    path: str, repo_id: str, token: str | None, private: bool = True, dry_run: bool = False
) -> dict:
    root = Path(path)
    if root.is_file():  # a single exported file (e.g. model.json): upload its folder-less contents
        files = [root.name]
    else:
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    if not files:
        raise StudioError("The model directory is empty; nothing to upload.")
    if dry_run:
        return {
            "repo_id": repo_id,
            "private": private,
            "files": files,
            "url": f"https://huggingface.co/{repo_id}",
            "uploaded": False,
        }
    if not token:
        raise StudioError("HF_TOKEN is required to push to the Hub.")
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise StudioError("Install huggingface_hub: pip install '.[hub]'.") from exc
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    if root.is_file():
        api.upload_file(path_or_fileobj=str(root), path_in_repo=root.name, repo_id=repo_id)
    else:
        api.upload_folder(folder_path=str(root), repo_id=repo_id)
    return {
        "repo_id": repo_id,
        "private": private,
        "files": files,
        "url": f"https://huggingface.co/{repo_id}",
        "uploaded": True,
    }
