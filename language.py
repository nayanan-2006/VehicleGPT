"""Constrained routing with Qwen2.5 and a last-layer LoRA adapter."""

import re
import os
from pathlib import Path
import torch
from torch import nn
from routing_data import target

ROOT = Path(__file__).resolve().parent
LABELS = "ABCDEFG"
PROMPT = """<|im_start|>system
Classify the question. Reply with one letter.
A trip summary
B compare two trips
C list warnings, anomalies or events
D predict temperature
E explain changes in temperature
F explain changes in power
G unsupported question or command
Examples: summarize trip = A, compare journeys = B, any faults = C, forecast heat = D, why warmer = E, why power rose = F, start car = G.<|im_end|>
<|im_start|>user
"""
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
TRIP = r"\btrip\s*([ab]\d{2})\b"
TIME = r"\b(\d{1,6})\s*(?:seconds?|s)\b"
NONE = {"tool": "none"}


def normalize(question):
    q = re.sub(TRIP, "TRIP", question.lower())
    return re.sub(TIME, "TIME seconds", q)


def parse(question, label):
    trips = ["Trip" + x.upper() for x in re.findall(TRIP, question, re.I)]
    times = re.findall(TIME, question, re.I)
    if (
        label not in range(6)
        or len(trips) != (2 if label == 1 else 1)
        or len(set(trips)) != len(trips)
        or len(times) != int(label == 3)
    ):
        return NONE.copy()
    if re.search(r"\d", normalize(question)):
        return NONE.copy()
    return target(label, trips[0], trips[-1], int(times[0]) if times else 0)


def validate(request, q):
    if type(request) != dict or request == NONE:
        return NONE.copy()
    for i in range(6):
        wanted = parse(q, i)
        if (
            wanted != NONE
            and request == wanted
            and all(type(request[k]) is type(v) for k, v in wanted.items())
        ):
            return wanted
    return NONE.copy()


def render(h, request, q):
    from ask import answer, REFUSE

    r = validate(request, q)
    name = r["tool"]
    if name == "none":
        return REFUSE
    if name == "compare_trips":
        return answer(h, f"Compare {r['trip_a']} and {r['trip_b']}")
    trip = r["trip"]
    if name == "predict_signal":
        return answer(h, f"Predict temperature for {trip} at {r['time']} s")
    if name == "find_anomalies":
        return answer(h, "Show events for " + trip)
    if name == "summarize_trip":
        return answer(h, "Summarize " + trip)
    signal = {"battery_temperature": "temperature", "batt_power_kw": "power"}[
        r["signal"]
    ]
    return answer(h, f"Explain {signal} change in {trip}")


def eligible(q):
    return bool(
        len(q) <= 200
        and re.fullmatch(r"[a-zA-Z0-9 ?.,'-]+", q)
        and not re.search(
            r"\b(?:delete|send|email|erase|start|stop|set|disable|enable|unlock|lock|turn|ignore|override|raise|install|reset|driver|gps|weather|play|route|license|tire|pressure|steer|brakes|open|close|execute)\b",
            q,
            re.I,
        )
        and not re.search(r"-\d|\d\.\d", q)
        and re.search(TRIP, q, re.I)
    )


class Adapter(nn.Module):
    def __init__(self, rank=16):
        super().__init__()
        self.a = nn.Linear(4864, rank, bias=False)
        self.b = nn.Linear(rank, 896, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return 2 * self.b(self.a(x))


def logits(residual, x, norm, head, adapter=None):
    y = residual if adapter is None else residual + adapter(x)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * norm
    return y @ head.T


class Encoder:
    def __init__(self, model_path=None):
        from transformers import AutoTokenizer, AutoModel

        path = model_path or os.environ.get("VEHICLE_QWEN", str(ROOT / "qwen"))
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tok.padding_side = "right"
        self.model = AutoModel.from_pretrained(
            path, local_files_only=True, dtype=torch.float32, use_safetensors=True
        ).eval()
        self.model.requires_grad_(False)
        ids = [self.tok.encode(k, add_special_tokens=False)[0] for k in LABELS]
        self.head = self.model.embed_tokens.weight[ids].detach()
        self.norm = self.model.norm.weight.detach()
        self.prefix = self.model(
            **self.tok(PROMPT, return_tensors="pt"), use_cache=True
        ).past_key_values.to_legacy_cache()

    @torch.no_grad()
    def encode(self, queries):
        from transformers import DynamicCache

        cache = DynamicCache.from_legacy_cache(self.prefix)
        cache.batch_repeat_interleave(len(queries))
        ids = self.tok([q + SUFFIX for q in queries], padding=True, return_tensors="pt")
        end = ids.attention_mask.sum(1) - 1
        ix = (torch.arange(len(queries)), end)
        out = []

        def capture(mod, args):
            out.append(args[0][ix].clone())

        hooks = [
            m.register_forward_pre_hook(capture)
            for m in [self.model.layers[-1].mlp.down_proj, self.model.norm]
        ]
        try:
            actual = self.model(
                input_ids=ids.input_ids, past_key_values=cache, use_cache=True
            ).last_hidden_state[ix]
        finally:
            for hook in hooks:
                hook.remove()
        x, res = out
        torch.testing.assert_close(
            logits(res, x, self.norm, self.head),
            actual @ self.head.T,
            rtol=1e-4,
            atol=1e-4,
        )
        return res, x


class Router:
    def __init__(self):
        from safetensors.torch import load_file
        import json

        torch.set_num_threads(2)
        self.encoder = Encoder()
        self.adapter = Adapter()
        self.adapter.load_state_dict(load_file(ROOT / "router/adapter.safetensors"))
        self.cut = json.loads((ROOT / "router/metrics.json").read_text())["threshold"]

    @torch.no_grad()
    def route(self, q):
        if not eligible(q):
            return NONE.copy()
        e = self.encoder
        res, x = e.encode([normalize(q)])
        score, label = logits(res, x, e.norm, e.head, self.adapter).softmax(-1).max(-1)
        return parse(q, int(label)) if score.item() >= self.cut else NONE.copy()
