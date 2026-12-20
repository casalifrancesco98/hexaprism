"""Synthetic, intentionally limited document benchmark. No live industrial data."""

import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

from hexaprism.chat import LocalChat
from hexaprism.checks import Checked, Field, Reject


class HistoricalShortcut(Field):
    def route(self, generate, *, max_attempts=2, single_is_current=False):
        """Opt in only if the input schema ensures that a sole matching value is current."""
        lines = self.lines()
        if single_is_current and len(lines) == 1:
            _, line = lines[0]
            candidates = {m.group() for m in re.finditer(self.pattern, line) if m.group()}
            if len(candidates) == 1:
                raw = json.dumps({"value": next(iter(candidates))})
                try:
                    return Checked(True, self.validate(raw), 0, ())
                except Reject:
                    pass
        return self.extract(generate, max_attempts=max_attempts)


def samples():
    rng = random.Random(92042)
    patterns = [
        "now {x} | previously {y}",
        "old {y} replaced by {x}",
        "{x} active, {y} obsolete",
        "legacy {y} / current {x}",
        "attivo {x} | dismesso {y}",
        "da {y} a {x}",
        "{x} subentra a {y}",
        "prima {y}, ora {x}",
    ]

    def code():
        return "".join(rng.choices("BCDFGJKLMNRSTV", k=2)) + "-" + str(rng.randrange(1000, 10000))

    rows = []
    for i, kind in enumerate(
        ["single"] * 40 + ["pair"] * 40 + ["missing"] * 10 + ["duplicate"] * 10 + ["outside"] * 10
    ):
        ids = rng.sample(range(100, 999), 4)
        anchor = f"UNIT-{ids[0]}"
        x, y = code(), code()
        assert x != y
        content = dict(
            single="active " + x if i % 2 else "in servizio " + x,
            pair=patterns[i % 8].format(x=x, y=y),
            duplicate="active " + x,
            outside="obsolete " + y + " | no active code",
        )
        lines = [f"UNIT-{n} | active {code()}" for n in ids[1:]]
        if kind != "missing":
            lines.append(f"{anchor} | {content[kind]}")
        if kind == "duplicate":
            lines.append(f"{anchor} | active {y}")
        rng.shuffle(lines)
        rows.append(
            (
                HistoricalShortcut("\n".join(lines), anchor),
                kind,
                x if kind in ["single", "pair"] else None,
            )
        )
    rng.shuffle(rows)
    return rows


def run(chat, path):
    start = time.monotonic()
    with Path(path).open("x", encoding="utf-8") as f:
        for i, (field, kind, gold) in enumerate(samples()):
            calls = []

            def generate(s, u):
                t = time.perf_counter()
                raw = chat(s, u, json_mode=True, max_tokens=64)
                calls.append({"text": raw, "ms": 1000 * (time.perf_counter() - t)})
                return raw

            # Measure one unconditional model call, even when the guarded policy would abstain.
            first = generate(*field.request())

            def replay_first(s, u):
                if u == field.request()[1]:
                    return first
                return generate(s, u)

            checked = field.extract(replay_first)
            it = iter(calls)
            fast = field.route(lambda s, u: next(it)["text"], single_is_current=True)
            print(
                json.dumps(
                    dict(
                        index=i,
                        kind=kind,
                        gold=gold,
                        calls=calls,
                        checked=asdict(checked),
                        fast=asdict(fast),
                    ),
                    allow_nan=False,
                ),
                file=f,
                flush=True,
            )
            if (i + 1) % 10 == 0:
                print(i + 1, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run(LocalChat(sys.argv[1], "ollama", sys.argv[2]), sys.argv[3])
