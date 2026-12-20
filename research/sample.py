"""Deterministic split of MMMLU IT. No item or correct answer is redistributed here."""

import csv, hashlib, random, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "https://huggingface.co/datasets/openai/MMMLU/resolve/325a01dc3e173cac1578df94120499aaca2e2504/test/mmlu_IT-IT.csv"
DIGEST = "42c59e0902f0915b0e172aaa7d2e8f3bbf91f469983e900bba7441082d859996"
SUBJECTS = "elementary_mathematics high_school_mathematics conceptual_physics prehistory philosophy high_school_microeconomics high_school_macroeconomics global_facts formal_logic machine_learning".split()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def norm(s):
    return " ".join(s.casefold().split())


def split(path):
    if sha(path) != DIGEST:
        raise ValueError("Unexpected dataset checksum")
    with open(path, encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    excluded = json.loads((ROOT / "excluded.json").read_text())
    seen = {norm(rows[n]["Question"]) for n in excluded}
    assert len(seen) == 2040
    rng = random.Random(424216)
    samples = {k: [] for k in ("calibration", "test", "replication")}
    for s in SUBJECTS:
        seq = []
        for i, r in enumerate(rows):
            if r["Subject"] != s:
                continue
            q, *opts = [r[k].strip() for k in ("Question", *"ABCD")]
            if not all([q, *opts]) or len(set(map(norm, opts))) != 4 or norm(q) in seen:
                continue
            if len(q) + sum(map(len, opts)) >= 265 or r["Answer"] not in list("ABCD"):
                continue
            if re.search(
                r"precedent|sopra elenc|sopracitat|suddett|di cui sopra|\b[A-D]\s+(?:e|o|ed)\s+[A-D]\b|<\|",
                " ".join([q, *opts]),
                re.I,
            ):
                continue
            seq.append(
                dict(
                    row=i,
                    subject=s,
                    q=q,
                    options=opts,
                    answer="ABCD".index(r["Answer"]),
                )
            )
            seen.add(norm(q))
        if len(seq) < 38:
            raise ValueError((s, len(seq)))
        rng.shuffle(seq)
        for k, sub in zip(samples, [seq[:6], seq[6:22], seq[22:38]]):
            samples[k] += sub
    for k, items in samples.items():
        rng.shuffle(items)
    return samples


def indices(data):
    return {k: [r["row"] for r in rows] for k, rows in data.items()}


if __name__ == "__main__":
    s = split(sys.argv[1])
    print({k: len(v) for k, v in s.items()})
    target = ROOT / "split.json"
    if target.exists():
        assert indices(s) == json.loads(target.read_text())
    else:
        target.write_text(json.dumps(indices(s), indent=1) + "\n")
    print(sha(target))
