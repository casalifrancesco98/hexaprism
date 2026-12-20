"""Build optional GGUF profiles from the 60 development rows. Never train on held outcomes."""

from pathlib import Path
import sys
from sample import split, ROOT
from analyze import MODELS, lines, evaluate_one
from hexaprism.calibration import fit, key


def main(csv, source, target):
    from collect import WEIGHTS

    dev = split(csv)["calibration"]
    target.mkdir(exist_ok=True, parents=True)
    for k in MODELS:
        examples = lines(source / (k + ".jsonl"))[:60]
        assert [x["row"] for x in examples] == [x["row"] for x in dev]
        assert all(x["part"] == "calibration" for x in examples)
        results = list(map(evaluate_one, examples))
        for m in ["single", "adaptive", "balanced", "bounded", "probability"]:
            identity = f"hexaprism/1.0/it1/gguf:{WEIGHTS[k]}/{m}/4"
            profile = fit(
                [(r[m]["support"], r[m]["hit"]) for r in results],
                identity,
                [key(x["q"]) for x in dev],
            )
            profile.save(target / f"{k}-{m}.json")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
