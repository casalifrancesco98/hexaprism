"""Build the portable report from measured results. No dependencies beyond Python."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def build():
    def read(name):
        return json.loads((ROOT / "runs" / name).read_text(encoding="utf-8"))

    data = dict(summary=read("summary.json"), **read("extra.json"))
    view = (ROOT / "report.html.in").read_text(encoding="utf-8")
    return view.replace(
        "__RUN__", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    )


if __name__ == "__main__":
    (ROOT.parent / "Hexaprism_1.0_Report.html").write_text(build(), encoding="utf-8")
