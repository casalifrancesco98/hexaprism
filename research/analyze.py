"""Recompute the portable study from saved logits. No model or network required."""

import csv
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from sample import ROOT, SUBJECTS, sha

from hexaprism.bounded import Centre
from hexaprism.calibration import fit
from hexaprism.choices import View, combine

MODELS = ("q15", "q05", "smol")
METHODS = ("single", "balanced", "adaptive", "probability", "bounded", "vote", "vote_fast")


def exact(a, b):
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / (2**n))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(p):
    return [json.loads(r) for r in Path(p).read_text(encoding="utf-8").splitlines()]


def interval(values, groups, seed=42118):
    """Resample within the 20 subject-by-cohort strata."""
    data = np.array(values, float)
    rng = np.random.default_rng(seed)
    sums = np.zeros(10000)
    for k in sorted(set(groups)):
        z = data[[v == k for v in groups]]
        sums += rng.choice(z, (10000, len(z)), replace=True).sum(1)
    return np.percentile(sums / len(data), [2.5, 97.5]).tolist()


def evaluate_one(r):
    opts = tuple(str(r["rank"].index(i)) for i in range(4))
    z = [View(**v) for v in r["views"]]
    assert len(z) == 4 and all(
        v.kind == "logit"
        and v.ms > 0
        and len(v.scores) == 4
        and all(math.isfinite(x) for x in v.scores)
        for v in z
    )
    for k, v in enumerate(z):
        assert v.shift == k and v.scores[v.choice] == max(v.scores)

    def prob(seq, early):
        centre = Centre(opts)
        for v in seq:
            d = centre.add(v, early)
            if d:
                return d
        raise AssertionError

    votes = [
        replace(v, kind="vote", scores=tuple(float(i == v.choice) for i in range(4))) for v in z
    ]
    d = dict(
        single=combine(opts, z[:1]),
        balanced=combine(opts, z),
        adaptive=combine(opts, z[:2] if z[0].choice == z[1].choice else z),
        probability=prob(z, False),
        bounded=prob(z, True),
        vote=prob(votes, False),
        vote_fast=prob(votes, True),
    )
    assert d["bounded"].index == d["probability"].index and d["vote_fast"].index == d["vote"].index
    out = {
        m: dict(
            index=a.index,
            calls=len(a.views),
            hit=int(a.index == r["gold"]),
            ms=sum(v.ms for v in a.views),
            tied=a.tied,
            support=a.support if hasattr(a, "support") else a.margin_lower_bound,
        )
        for m, a in d.items()
    }
    for k in ("row", "part", "subject", "gold"):
        out[k] = r[k]
    return out


def analyze(records, key):
    split = load(ROOT / "split.json")
    assert [r["row"] for r in records] == sum(split.values(), [])
    assert [r["part"] for r in records] == [k for k in split for _ in split[k]]
    assert len(records) == len(set(r["row"] for r in records)) == 380
    for part, size in [("calibration", 6), ("test", 16), ("replication", 16)]:
        assert Counter(r["subject"] for r in records if r["part"] == part) == Counter(
            {s: size for s in SUBJECTS}
        )
    joined = list(map(evaluate_one, records))
    dev = joined[:60]
    held = joined[60:]
    groups = [(r["part"], r["subject"]) for r in held]
    out = {}
    for m in METHODS:
        v = [r[m] for r in held]
        gains = sum(r[m]["hit"] > r["single"]["hit"] for r in held)
        losses = sum(r[m]["hit"] < r["single"]["hit"] for r in held)
        acc = [r[m]["hit"] for r in held]
        delta = [100 * (r[m]["hit"] - r["single"]["hit"]) for r in held]
        out[m] = dict(
            n=len(v),
            hits=sum(acc),
            accuracy=statistics.mean(acc),
            halves=[sum(acc[:160]), sum(acc[160:])],
            gains=gains,
            losses=losses,
            delta_pp=statistics.mean(delta),
            ci_pp=interval(delta, groups),
            p=exact(gains, losses),
            changes=sum(r[m]["index"] != r["single"]["index"] for r in held),
            calls=sum(a["calls"] for a in v),
            stopped=sum(a["calls"] < 4 for a in v),
            ties=sum(a["tied"] for a in v),
            mean_ms=statistics.mean(a["ms"] for a in v),
        )
        if m in ("single", "balanced", "adaptive"):
            model = fit([(r[m]["support"], r[m]["hit"]) for r in dev], key + "/" + m)
            cal = [model.predict(r["support"], key + "/" + m) for r in v]
            sq = [(p - t) ** 2 for p, t in zip(cal, acc)]
            raw = [(r["support"] - r["hit"]) ** 2 for r in v]
            diffs = [a - b for a, b in zip(sq, raw)]
            out[m].update(
                cal_brier=statistics.mean(sq),
                raw_brier=statistics.mean(raw),
                constant_brier=statistics.mean((model.rate - t) ** 2 for t in acc),
                cal_delta_ci=interval(diffs, groups),
                selected=sum(p >= 0.7 for p in cal),
                selected_hits=sum(p >= 0.7 and t for p, t in zip(cal, acc)),
            )
            for r, p in zip(held, cal):
                r[m]["confidence"] = p
    b = out["balanced"]
    s = out["single"]
    by_subject = {}
    for topic in SUBJECTS:
        by_subject[topic] = {
            m: sum(r[m]["hit"] for r in held if r["subject"] == topic) for m in METHODS
        }
    return dict(
        methods=out,
        by_subject=by_subject,
        criterion=b["p"] < 0.05 and all(a > c for a, c in zip(b["halves"], s["halves"])),
        mismatches=sum(r["probability"]["index"] != r["bounded"]["index"] for r in held),
        saved=out["probability"]["calls"] - out["bounded"]["calls"],
        time_saved_replay=1 - out["bounded"]["mean_ms"] / out["probability"]["mean_ms"],
    ), held


def main(folder):
    folder = Path(folder)
    lock = load(folder / "lock.json")
    # Only the historical run used the archived files. Fresh runs
    # are checked against the current collector and scoring backend.
    archived = lock == load(ROOT / "runs" / "lock.json")
    for s, h in lock.items():
        path = ROOT / s
        if archived and s in (
            "collect.py", "../src/hexaprism/gguf.py", "../src/hexaprism/choices.py"
        ):
            path = ROOT / "frozen" / path.name
        assert sha(path) == h, s
    assert sha(ROOT / "split.json") == load(ROOT / "plan.json")["sampleSHA"]
    out = {}
    predictions = []
    for key in MODELS:
        out[key], rows = analyze(lines(folder / (key + ".jsonl")), key)
        predictions.extend((key, r) for r in rows)
        print(key, [(m, s["hits"], s["calls"]) for m, s in out[key]["methods"].items()])
    out["primary_pass"] = out["q15"]["criterion"]
    (folder / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "part",
                "row",
                "subject",
                "gold",
                *METHODS,
                "bounded_calls",
                "adaptive_calls",
                "single_confidence",
                "balanced_confidence",
            ]
        )
        for k, r in predictions:
            writer.writerow(
                [
                    k,
                    r["part"],
                    r["row"],
                    r["subject"],
                    r["gold"],
                    *[r[m]["index"] for m in METHODS],
                    r["bounded"]["calls"],
                    r["adaptive"]["calls"],
                    r["single"]["confidence"],
                    r["balanced"]["confidence"],
                ]
            )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs")
