"""Optional one-time model setup. No trip data is transmitted."""

from pathlib import Path
from huggingface_hub import hf_hub_download
import hashlib
import shutil

revision = "7ae557604adf67be50417f59c2c2f167def9a775"
dest = Path("qwen")
dest.mkdir(exist_ok=True)
for name in (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model.safetensors",
    "LICENSE",
):
    path = dest / name
    if not path.exists():
        source = hf_hub_download(
            repo_id="Qwen/Qwen2.5-0.5B-Instruct", revision=revision, filename=name
        )
        shutil.copyfile(source, path)
with (dest / "model.safetensors").open("rb") as f:
    if (
        hashlib.file_digest(f, "sha256").hexdigest()
        != "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
    ):
        raise ValueError("Unexpected base weights")
print("Verified base weights")
