"""Independent follow-up on new synthetic codes with distractors. Compare both prompts."""

import json
import random
import sys
import time
from dataclasses import asdict

from status_test import confirmed as verbose

from hexaprism.chat import Incomplete, LocalChat
from hexaprism.checks import Field
from hexaprism.evidence import confirmed, status


def sample():
    rng = random.Random(74189)
    data = []
    for i in range(96):

        def code():
            return "".join(rng.choices("ALMTVRDFX", k=2)) + "-" + str(rng.randrange(1000, 9999))

        x, y = code(), code()
        assert x != y
        label = f"Asset-{rng.randrange(1000, 9999)}"
        row = (
            rng.choice(["attivo", "ACTIVE", "corrente", "current"])
            + rng.choice([" ", ": ", " = "])
            + x
        )
        if i < 32:
            kind = "single"
        elif i < 64:
            kind = "pair"
            other = rng.choice(["old", "dismesso", "obsolete"]) + " " + y
            row = " | ".join([row, other][:: (-1 if i % 2 else 1)])
        else:
            kind = "review"
            row = [
                "obsolete " + x,
                "not active " + x,
                "active " + x + " | active " + y,
                "current " + x + " | old " + x,
            ][i % 4]
        lines = [label + " | " + row] + [f"Spare-{k} | current " + code() for k in range(3)]
        rng.shuffle(lines)
        data.append((Field("\n".join(lines), label), kind, x if i < 64 else None))
    rng.shuffle(data)
    return data


def run(chat, path):
    with open(path, "x", encoding="utf-8") as file:
        for i, (field, kind, gold) in enumerate(sample()):
            output = {"index": i, "kind": kind, "gold": gold, "rules": asdict(status(field))}
            for name, method in [("verbose", verbose), ("focused", confirmed)][
                :: (-1 if i % 2 else 1)
            ]:
                calls = []

                def generate(s, u):
                    t = time.perf_counter()
                    try:
                        raw = chat(s, u, max_tokens=64, json_mode=True)
                    except Incomplete:
                        calls.append([None, 1000 * (time.perf_counter() - t)])
                        raise
                    calls.append([raw, 1000 * (time.perf_counter() - t)])
                    return raw

                output[name] = {"result": asdict(method(field, generate)), "calls": calls}
            print(json.dumps(output, allow_nan=False), file=file, flush=True)
            if (i + 1) % 12 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    run(LocalChat(sys.argv[1], "ollama", sys.argv[2]), sys.argv[3])
