"""Independent requests, fixed-prefix reuse only. The prefix is restored per request."""

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from collect import WEIGHTS
from sample import ROOT, indices, sha, split

from hexaprism.bounded import bounded
from hexaprism.choices import choose
from hexaprism.gguf import ChatMLScorer, messages


def run(model, csv, path):
    assert sha(model) == WEIGHTS["q15"]
    g = split(csv)
    assert indices(g) == json.loads((ROOT / "split.json").read_text())
    rows = []
    for group in ("test", "replication"):
        by = defaultdict(list)
        for r in g[group]:
            by[r["subject"]].append(r)
        rows.extend(v[0] for v in by.values())
    random.Random(420399).shuffle(rows)
    with ChatMLScorer(model, language="it") as score, Path(path).open("x", encoding="utf-8") as file:
        warm = ("Quale numero viene dopo il due?", list("1234"))
        bounded(score, *warm, early=False)
        sysmsg = messages(*warm, language="it")[0]
        keep = len(score.encode(f"<|im_start|>system\n{sysmsg}<|im_end|>\n<|im_start|>user\n")) - 1
        for i, r in enumerate(rows):
            order = ["single", "probability", "bounded"]
            if i % 2:
                order.reverse()
            rec = {"row": r["row"], "order": order}
            for k in order:
                score.model.n_tokens = keep
                t = time.perf_counter()
                args = score, r["q"], r["options"]
                d = (
                    choose(*args, strategy="single")
                    if k == "single"
                    else bounded(*args, early=k == "bounded")
                )
                rec[k] = {
                    "ms": (time.perf_counter() - t) * 1000,
                    "index": d.index,
                    "calls": len(d.views),
                }
            print(json.dumps(rec), file=file, flush=True)
            print(i + 1, rec["bounded"]["calls"], flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
