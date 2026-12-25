"""Fit a rank-16 update on the final Qwen MLP down projection."""

from language import (
    Encoder,
    Adapter,
    normalize,
    parse,
    validate,
    eligible,
    logits,
    NONE,
)
from routing_data import generate
import torch, json, sys
from pathlib import Path
from safetensors.torch import save_file, load_file

torch.set_num_threads(2)
torch.manual_seed(42)
root = Path("router")
generate()
splits = [
    [json.loads(line) for line in (root / (part + ".jsonl")).read_text().splitlines()]
    for part in ["train", "validation", "test"]
]
texts = [sorted(set(normalize(r["question"]) for r in s)) for s in splits]
queries = sum(texts, [])
assert len(queries) == len(set(queries))
print("Distinct normalized inputs", list(map(len, texts)), flush=True)
index = {q: i for i, q in enumerate(queries)}
if "--cached" not in sys.argv:
    e = Encoder()
    features = []
    for i in range(0, len(queries), 32):
        features.append(e.encode(queries[i : i + 32]))
        print("Encoded", min(len(queries), i + 32), flush=True)
    res, x = [torch.cat(v) for v in zip(*features)]
    norm, head = e.norm.contiguous(), e.head.contiguous()
    save_file(
        dict(res=res, x=x, norm=norm, head=head), str(root / "features.safetensors")
    )
    (root / "questions.json").write_text(json.dumps(queries))
    del e
else:
    assert queries == json.loads((root / "questions.json").read_text())
    f = load_file(root / "features.safetensors")
    res, x, norm, head = [f[k] for k in ["res", "x", "norm", "head"]]


def examples(part):
    return torch.tensor([index[normalize(r["question"])] for r in part]), torch.tensor(
        [int(r["group"].split("-")[1]) for r in part]
    )


tr, y = examples(splits[0])
va, v = examples(splits[1])
model = Adapter()
opt = torch.optim.AdamW(model.parameters(), lr=0.002)
lossfn = torch.nn.CrossEntropyLoss()
best = float("inf")
for epoch in range(100):
    opt.zero_grad()
    scores = logits(res, x, norm, head, model)
    loss = lossfn(scores[tr], y)
    validation = lossfn(scores[va], v).item()
    if validation < best:
        best = validation
        at = epoch
        save_file(model.state_dict(), str(root / "adapter.safetensors"))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
model.load_state_dict(load_file(root / "adapter.safetensors"))


@torch.no_grad()
def evaluate(part, adapter, cut=0.0, guard=False):
    ids, labels = examples(part)
    prob, classes = logits(res[ids], x[ids], norm, head, adapter).softmax(-1).max(-1)
    rows = []
    for r, c, p in zip(part, classes.tolist(), prob.tolist()):
        q = r["question"]
        req = parse(q, c) if p >= cut and (not guard or eligible(q)) else NONE.copy()
        rows.append(
            dict(
                question=q,
                expected=r["request"],
                predicted=req,
                confidence=p,
                valid=validate(req, q) == req,
            )
        )
    misses = [r for r in rows if r["expected"] != r["predicted"]]
    negatives = [r for r in rows if r["expected"] == NONE]
    return dict(
        n=len(rows),
        valid_rate=sum(r["valid"] for r in rows) / len(rows),
        exact=1 - len(misses) / len(rows),
        intent_accuracy=(classes == labels).float().mean().item(),
        false_accepts=sum(r["predicted"] != NONE for r in negatives),
        unsupported=len(negatives),
    ), misses


cut = max(
    [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
    key=lambda c: evaluate(splits[1], model, c, True)[0]["exact"],
)
results = {
    "threshold": cut,
    "best_epoch": at,
    "unique_normalized": list(map(len, texts)),
}
for name, m, c, g in [
    ("few_shot", None, 0, False),
    ("adapted", model, 0, False),
    ("deployed", model, cut, True),
]:
    results[name], misses = evaluate(splits[2], m, c, g)
    (root / (name + "_errors.json")).write_text(json.dumps(misses, indent=2))
(root / "metrics.json").write_text(json.dumps(results, indent=2))
print(results)
