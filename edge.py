"""CPU inference for Qwen2.5-0.5B with merged LoRA and per-output-channel INT8 weights."""

from pathlib import Path
import json, torch
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
from language import ROOT, normalize, PROMPT, SUFFIX, eligible, NONE, parse


def rms(x, gain):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gain


class EdgeRouter:
    @torch.no_grad()
    def __init__(self, path=ROOT / "edge_model"):
        torch.set_num_threads(2)
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.layers = [load_file(path / f"{i}.safetensors") for i in range(24)]
        self.head = load_file(path / "head.safetensors")
        self.emb = torch.from_file(
            str(path / "tokens.bf16"), size=151936 * 896, dtype=torch.bfloat16
        ).view(-1, 896)
        self.cut = json.loads((ROOT / "router/metrics.json").read_text())["threshold"]

        self.cache = []
        self.scratch = torch.empty(4864 * 896)
        self.run(self.tok.encode(PROMPT).ids, True)

    @torch.no_grad()
    def run(self, ids, prefix=False):
        x = self.emb[ids].float()
        n = len(ids)
        offset = 0 if prefix else self.cache[0][0].shape[1]
        pos = torch.arange(offset, offset + n)
        angles = pos[:, None] * (1 / (1e6 ** (torch.arange(0, 64, 2).float() / 64)))
        angles = torch.cat([angles, angles], dim=-1)
        cos, sin = angles.cos(), angles.sin()
        mask = torch.arange(offset + n)[None, :] <= pos[:, None]

        def rope(v):
            v = v.view(n, -1, 64).transpose(0, 1)
            return v * cos + torch.cat([-v[..., 32:], v[..., :32]], dim=-1) * sin

        for i, layer in enumerate(self.layers):

            def linear(key, u):
                name = key + ".weight"
                w = layer[name]
                buf = self.scratch[: w.numel()].view_as(w)
                buf.copy_(w)
                z = F.linear(u, buf) * layer[name + ".scale"]
                return z + layer.get(key + ".bias", 0)

            h = rms(x, layer["input_layernorm.weight"])
            q = rope(linear("self_attn.q_proj", h))
            k = rope(linear("self_attn.k_proj", h))
            v = linear("self_attn.v_proj", h).view(n, 2, 64).transpose(0, 1)
            if prefix:
                self.cache.append((k, v))
            else:
                k0, v0 = self.cache[i]
                k = torch.cat([k0, k], dim=1)
                v = torch.cat([v0, v], dim=1)
            a = F.scaled_dot_product_attention(
                q, k.repeat_interleave(7, 0), v.repeat_interleave(7, 0), attn_mask=mask
            )
            x = x + linear("self_attn.o_proj", a.transpose(0, 1).reshape(n, 896))
            h = rms(x, layer["post_attention_layernorm.weight"])
            x = x + linear(
                "mlp.down_proj",
                F.silu(linear("mlp.gate_proj", h)) * linear("mlp.up_proj", h),
            )
        return rms(x[-1], self.head["norm"]) @ self.head["head"].T

    def route(self, q):
        if not eligible(q):
            return NONE.copy()
        p, label = (
            self.run(self.tok.encode(normalize(q) + SUFFIX).ids).softmax(-1).max(-1)
        )
        return parse(q, label.item()) if p.item() >= self.cut else NONE.copy()
