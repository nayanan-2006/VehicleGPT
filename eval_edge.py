from edge import EdgeRouter
from language import normalize, eligible, parse, NONE
import json
from pathlib import Path

m = EdgeRouter()
cache = {}
out = {}
for split in ["test", "challenge"]:
    data = (
        [json.loads(r) for r in Path("router/test.jsonl").read_text().splitlines()]
        if split == "test"
        else json.load(open("router/challenge.json"))
    )
    misses = []
    for row in data:
        q = row["question"]
        expected = row.get("expected", row.get("request"))
        text = normalize(q)
        if not eligible(q):
            req = NONE
        else:
            if text not in cache:
                p, label = (
                    m.run(
                        m.tok.encode(text + "<|im_end|>\n<|im_start|>assistant\n").ids
                    )
                    .softmax(-1)
                    .max(-1)
                )
                cache[text] = label.item() if p.item() >= m.cut else 6
            req = parse(q, cache[text])
        if req != expected:
            misses.append(dict(question=q, expected=expected, predicted=req))
    out[split] = dict(
        total=len(data),
        correct=len(data) - len(misses),
        false_accepts=sum(r["expected"] == NONE for r in misses),
    )
    print(split, out[split], flush=True)
    Path(f"router/edge_{split}_errors.json").write_text(json.dumps(misses, indent=2))
Path("router/edge_metrics.json").write_text(json.dumps(out, indent=2))
