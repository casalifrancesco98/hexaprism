"""Verify the frozen run without the models or MMMLU. Requires NumPy and an installed package."""

import json, sys, hashlib, math, subprocess
from pathlib import Path
import tempfile, shutil
import analyze
from audit_extra import extraction, timing
from sample import ROOT, sha


def same(a, b):
    if type(a) == dict:
        assert set(a) == set(b)
        for k in a:
            same(a[k], b[k])
    elif type(a) == list:
        assert len(a) == len(b)
        for i, j in zip(a, b, strict=True):
            same(i, j)
    elif type(a) == float:
        assert math.isclose(a, b, abs_tol=1e-10)
    else:
        assert a == b


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    folder = ROOT / "runs"
    old = ROOT / "internal"
    for s in (old / "SHA256SUMS").read_text().splitlines():
        h, name = s.split("  ")
        assert sha(old / name) == h, name
    subprocess.run([sys.executable, str(old / "verify42.py")], check=True)
    for s in (folder / "SHA256SUMS").read_text().splitlines():
        h, name = s.split("  ")
        assert sha(folder / name) == h, name
    dev = json.loads((ROOT / "excluded.json").read_text())
    new = sum(json.loads((ROOT / "split.json").read_text()).values(), [])
    assert len(set(dev)) == 2040 and len(set(new)) == 380 and set(dev).isdisjoint(new)
    with tempfile.TemporaryDirectory() as td:
        target = Path(td)
        for p in list(folder.glob("*.jsonl")) + [folder / "lock.json"]:
            shutil.copy2(p, target / p.name)
        analyze.main(target)
        same(analyze.load(folder / "summary.json"), analyze.load(target / "summary.json"))
        same(
            analyze.load(folder / "extra.json"),
            dict(extraction=extraction(target), timing=timing(target)),
        )
        import csv

        with (folder / "predictions.csv").open() as a, (target / "predictions.csv").open() as b:
            for i, (r, s) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True)):
                if not i:
                    assert r == s
                else:
                    assert r[:-2] == s[:-2]
                    same(list(map(float, r[-2:])), list(map(float, s[-2:])))
            assert i == 960
    print("Verified 3 x 320 held evaluations, 20 timed triples and 286 synthetic records.")


if __name__ == "__main__":
    main()
