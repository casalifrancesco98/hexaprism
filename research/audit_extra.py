"""Verify every synthetic decision against archived local responses and compare standalone times."""

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from analyze import lines
from sample import ROOT
from hexaprism.checks import strict_object, Reject
from hexaprism.evidence import status, confirmed
from hexaprism.chat import Incomplete
import status_test, focused, fields


def norm(result):
    return json.loads(json.dumps(asdict(result)))


def replay(calls):
    stream = iter(calls)

    def generate(_s, _u):
        text = next(stream)[0]
        if text is None:
            raise Incomplete("Incomplete Ollama response")
        return text

    return generate


def summarize(rows, method):
    def outcomes(r):
        if method == "unconditional":
            try:
                v = strict_object(r["calls"][0]["text"]).get("value")
            except Reject:
                v = None
            return v, 1
        val = r[method]
        if "result" in val:
            val = val["result"]
        return (val["value"]["value"] if val["accepted"] else None), val["attempts"]

    correct = wrong = review = missed = blocked = audited = 0
    for r in rows:
        v, calls = outcomes(r)
        if v is None:
            review += 1
            if r["gold"] is None:
                blocked += 1
            else:
                missed += 1
        elif v == r["gold"]:
            correct += 1
        else:
            wrong += 1
        audited += calls
    return dict(
        n=len(rows),
        answerable=sum(r["gold"] is not None for r in rows),
        correct=correct,
        wrong=wrong,
        review=review,
        missed=missed,
        blocked=blocked,
        calls=audited,
    )


def extraction(folder):
    result = {}
    for task, source, methods in [
        ("fields", fields.samples, ("unconditional", "checked", "fast")),
        ("status", status_test.sample, ("rules", "confirmed")),
        ("focused", focused.sample, ("rules", "verbose", "focused")),
    ]:
        data = lines(folder / (task + ".jsonl"))
        for i, ((field, kind, gold), r) in enumerate(zip(source(), data, strict=True)):
            assert (r["index"], r["kind"], r["gold"]) == (i, kind, gold)
            if task == "fields":
                vals = [(x["text"], x["ms"]) for x in r["calls"]]
                assert norm(field.extract(replay(vals))) == r["checked"]
                assert norm(field.route(replay(vals), single_is_current=True)) == r["fast"]
            else:
                assert norm(status(field)) == r["rules"]
                if task == "status":
                    assert norm(status_test.confirmed(field, replay(r["calls"]))) == r["confirmed"]
                else:
                    for m, func in [("verbose", status_test.confirmed), ("focused", confirmed)]:
                        assert norm(func(field, replay(r[m]["calls"]))) == r[m]["result"]
                        assert len(r[m]["calls"]) == r[m]["result"]["attempts"]
        result[task] = {m: summarize(data, m) for m in methods}
        if task == "focused":
            result[task]["truncated"] = {
                m: sum(x[0] is None for r in data for x in r[m]["calls"])
                for m in ("verbose", "focused")
            }
    return result


def timing(folder):
    t = lines(folder / "timing.jsonl")
    q = lines(folder / "q15.jsonl")[60:]
    assert len(t) == len(set(v["row"] for v in t)) == 20
    first = {}
    for r in q:
        first.setdefault((r["part"], r["subject"]), r["row"])
    assert {v["row"] for v in t} == set(first.values())
    for i, r in enumerate(t):
        assert r["order"] == ["single", "probability", "bounded"][:: 1 if i % 2 == 0 else -1]
        assert (
            r["single"]["calls"] == 1
            and r["probability"]["calls"] == 4
            and r["bounded"]["calls"] in (3, 4)
        )
        assert all(r[k]["ms"] > 0 for k in r["order"])
    x, y, z = [np.array([r[k]["ms"] for r in t]) for k in ("single", "probability", "bounded")]
    idx = np.random.default_rng(744).integers(0, len(t), (20000, len(t)))
    return dict(
        n=len(t),
        single=float(x.mean()),
        full=float(y.mean()),
        bounded=float(z.mean()),
        delta_pct=float(100 * (z.sum() / y.sum() - 1)),
        ci_pct=np.percentile(100 * (z[idx].sum(1) / y[idx].sum(1) - 1), [2.5, 97.5]).tolist(),
        mismatches=sum(r["probability"]["index"] != r["bounded"]["index"] for r in t),
        skipped=sum(4 - r["bounded"]["calls"] for r in t),
    )


if __name__ == "__main__":
    import sys

    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs"
    extra = dict(extraction=extraction(folder), timing=timing(folder))
    (folder / "extra.json").write_text(json.dumps(extra, indent=2, allow_nan=False) + "\n")
    print(extra)
