"""Weight-only INT8 export for the local Qwen intent classifier."""

from pathlib import Path
import shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from tokenizers import Tokenizer
from language import LABELS


def export(src, out):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True)
    for name in ["LICENSE", "tokenizer.json", "config.json"]:
        shutil.copyfile(src / name, out / name)
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    ids = [tok.encode(c).ids[0] for c in LABELS]
    with safe_open(src / "model.safetensors", framework="pt") as f:
        embed = f.get_tensor("model.embed_tokens.weight")
        save_file(
            {
                "head": embed[ids].float(),
                "norm": f.get_tensor("model.norm.weight").float(),
            },
            out / "head.safetensors",
        )
        # Per-token lookup. Never materialize the full float32 embedding table.
        with (out / "tokens.bf16").open("wb") as stream:
            embed.view(torch.int16).numpy().tofile(stream)
        adapter = load_file("router/adapter.safetensors")
        for i in range(24):
            prefix = f"model.layers.{i}."
            data = {}
            for key in f.keys():
                if not key.startswith(prefix):
                    continue
                name = key[len(prefix) :]
                w = f.get_tensor(key).float()
                if w.ndim == 2:
                    if i == 23 and name == "mlp.down_proj.weight":
                        w += 2 * (adapter["b.weight"] @ adapter["a.weight"])
                    scale = w.abs().amax(dim=1).clamp_min(1e-12) / 127
                    data[name + ".scale"] = scale
                    w = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
                data[name] = w
            save_file(data, out / f"{i}.safetensors")
            print(i, flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path("edge_model"))
