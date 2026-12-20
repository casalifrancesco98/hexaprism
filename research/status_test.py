"""Separate, seeded synthetic follow-up with an explicit input contract."""

import json
import random
import sys
import time
from dataclasses import asdict

from hexaprism.chat import LocalChat
from hexaprism.checks import Field, Reject, checked
from hexaprism.evidence import status


def confirmed(field, generate, *, max_attempts=2):
    """Require agreement of a model with the independent explicit-status rule."""
    evidence = status(field)
    if not evidence.accepted:
        return evidence

    def verify(raw):
        result = field.validate(raw)
        if result != evidence.value:
            raise Reject("The value must have explicit active status.")
        return result

    return checked(generate, *field.request(), verify, max_attempts=max_attempts)


def sample():
    rng = random.Random(74182)
    out = []
    valid = [
        "current={x}",
        "{x} in servizio",
        "IN SERVICE: {x}",
        "attiva {x}",
        "precedente {y}; corrente {x}",
        "{x} attivo, {y} dismesso",
        "{y} old | now {x}",
        "active: {x}; obsolete: {y}",
    ]
    negative = [
        "obsolete {x}",
        "not active {x}",
        "old {x}; active {x}",
        "current {x}; current {y}",
        "dismesso {x}",
        "active {x} | revoked",
        "inattivo {x}",
        "before {x}",
    ]
    unknown = [
        "the current replacement is {x}",
        "in uso da oggi {x}",
        "passaggio da {y} a {x}",
        "use {x} instead of {y}",
    ]
    for i, kind in enumerate(
        ["explicit"] * 40
        + ["unsafe"] * 24
        + ["unsupported"] * 8
        + ["duplicate"] * 4
        + ["missing"] * 4
    ):
        anchor = "DEV-" + str(100 + i)
        x, y = ("PV-" + str(k) for k in rng.sample(range(1000, 9000), 2))
        seq = {"explicit": valid, "unsafe": negative, "unsupported": unknown}.get(kind, valid)
        clause = seq[i % len(seq)].format(x=x, y=y)
        lines = [f"{anchor}0 | current KW-9037", "DEV-700 | active BR-1507"]
        if kind != "missing":
            lines.append(anchor + " | " + clause)
        if kind == "duplicate":
            lines.append(anchor + " | active " + y)
        rng.shuffle(lines)
        out.append(
            (
                Field("\n".join(lines), anchor),
                kind,
                x if kind in ["explicit", "unsupported"] else None,
            )
        )
    rng.shuffle(out)
    return out


def run(chat, path):
    with open(path, "x", encoding="utf-8") as file:
        for i, (field, kind, gold) in enumerate(sample()):
            calls = []

            def generate(s, u):
                start = time.monotonic()
                raw = chat(s, u, max_tokens=64, json_mode=True)
                calls.append([raw, 1000 * (time.monotonic() - start)])
                return raw

            result = confirmed(field, generate)
            print(
                json.dumps(
                    dict(
                        index=i,
                        kind=kind,
                        gold=gold,
                        rules=asdict(status(field)),
                        confirmed=asdict(result),
                        calls=calls,
                    )
                ),
                file=file,
                flush=True,
            )
            if (i + 1) % 10 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    run(LocalChat(sys.argv[1], "ollama", sys.argv[2]), sys.argv[3])
