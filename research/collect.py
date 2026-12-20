"""Capture all cyclic views, without exporting question or alternative text."""

import json, sys, time, platform, os
from pathlib import Path
from sample import ROOT, split, indices, sha
from hexaprism.choices import choose
from hexaprism.gguf import ChatMLScorer
from dataclasses import asdict
import llama_cpp

WEIGHTS = {
    "q15": "183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4",
    "q05": "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    "smol": "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
}


def run(key, path, csv, output):
    if sha(path) != WEIGHTS[key]:
        raise ValueError("Unexpected weights")
    data = split(csv)
    assert indices(data) == json.loads((ROOT / "split.json").read_text())
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    locked = {
        s: sha(ROOT / s)
        for s in [
            "sample.py",
            "split.json",
            "excluded.json",
            "plan.json",
            "collect.py",
            "../src/hexaprism/choices.py",
            "../src/hexaprism/gguf.py",
        ]
    }
    lock = output / "lock.json"
    if lock.exists():
        assert locked == json.loads(lock.read_text())
    else:
        lock.write_text(json.dumps(locked, indent=2) + "\n")
    items = [(part, item) for part, rows in data.items() for item in rows]
    recorded = output / (key + ".jsonl")
    done = (
        [json.loads(line)["row"] for line in recorded.read_text().splitlines()]
        if recorded.exists()
        else []
    )
    assert done == [r["row"] for _, r in items[: len(done)]]
    print(key, platform.python_version(), llama_cpp.__version__, sha(lock), flush=True)
    with ChatMLScorer(path, language="it") as model, recorded.open("a", encoding="utf8") as file:
        choose(model, "Quale numero viene dopo il due?", list("1234"))
        start = time.monotonic()
        for i, (part, item) in enumerate(items):
            if i < len(done):
                continue
            lengths = []

            def score(q, items):
                z = model(q, items)
                if max(z) == min(z):
                    raise ValueError("Suspicious constant output")
                lengths.append([model.last_tokens, model.last_reused])
                return z

            d = choose(score, item["q"], item["options"])
            rec = dict(
                row=item["row"],
                subject=item["subject"],
                part=part,
                views=[asdict(v) for v in d.views],
                tokens=lengths,
                rank=sorted(range(4), key=item["options"].__getitem__),
                gold=item["answer"],
            )
            print(
                json.dumps(rec, allow_nan=False, separators=(",", ":")),
                file=file,
                flush=True,
            )
            if (i + 1) % 10 == 0 or i < 3:
                print(key, i + 1, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
