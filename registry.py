from __future__ import annotations
import hashlib
import json
import os
import pathlib
from typing import Any

MANIFEST_PATH = pathlib.Path(__file__).resolve().parent / "manifests" / "hf_models.json"
CUSTOM_FOLDER_KEYS = (
    ("platonic_tokenizers", "platonic_tokenizers"),
    ("platonic_priors", "platonic_priors"),
    ("whisper", "whisper"),
    ("tts", "tts"),
    ("platonic_voices", "platonic_voices"),
)


def load_hf_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def register_folder_paths() -> dict[str, str]:
    registered: dict[str, str] = {}
    try:
        import folder_paths  # type: ignore

        models_root = pathlib.Path(folder_paths.models_dir)
        for key, sub in CUSTOM_FOLDER_KEYS:
            target = models_root / sub
            target.mkdir(parents=True, exist_ok=True)
            folder_paths.add_model_folder_path(key, str(target))
            registered[key] = str(target)
    except ImportError:
        base = pathlib.Path(os.environ.get("PLATONIC_MODELS_DIR", pathlib.Path.home() / ".cache" / "platonic_models"))
        for key, sub in CUSTOM_FOLDER_KEYS:
            target = base / sub
            target.mkdir(parents=True, exist_ok=True)
            registered[key] = str(target)
    return registered


def verify_sha256(path: pathlib.Path, expected_sha256: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {got}")


def resolve_pinned_artifact(
    repo_id: str,
    filename: str,
    auto_download: bool = True,
    models_root: pathlib.Path | None = None,
) -> pathlib.Path:
    manifest = load_hf_manifest()
    if repo_id not in manifest.get("repos", {}):
        raise KeyError(f"Unpinned HF repo: {repo_id}")
    repo_meta = manifest["repos"][repo_id]
    fmeta = next((f for f in repo_meta["files"] if f["filename"] == filename), None)
    if fmeta is None:
        raise KeyError(f"Unpinned file {filename} in {repo_id}")

    folder_key = fmeta["folder_key"]
    expected_sha = fmeta["sha256"]
    revision = repo_meta["revision"]
    if models_root is not None:
        local_dir = models_root / folder_key
    else:
        local_dir = pathlib.Path(register_folder_paths().get(folder_key, pathlib.Path.home() / ".cache" / "platonic_models" / folder_key))
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = local_dir / filename

    if local_path.is_file():
        verify_sha256(local_path, expected_sha)
        return local_path

    if os.environ.get("HF_HUB_OFFLINE", "0") == "1" or not auto_download:
        raise RuntimeError(f"Offline/auto_download disabled and pinned artifact missing: {local_path}")

    from huggingface_hub import hf_hub_download

    downloaded = pathlib.Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(local_dir),
        )
    )
    verify_sha256(downloaded, expected_sha)
    return downloaded
