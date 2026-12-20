"""Local command line interface. Results are UTF-8 JSON."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import __version__
from .app import STRATEGIES, Session, study
from .bounded import bounded
from .calibration import Calibration
from .chat import BackendError


def parser():
    p = argparse.ArgumentParser(
        prog="hexaprism",
        description="Inspect local model choices and check structured outputs.",
    )
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run a deterministic logic check. No language model.")
    for name in ("ask", "calibrate", "evaluate", "extract", "lab"):
        c = commands.add_parser(name)
        c.add_argument("--backend", choices=["ollama", "openai", "gguf"], default="ollama")
        c.add_argument("--model", required=name != "extract", help="Local name or ChatML GGUF path")
        if name != "extract":
            c.add_argument(
                "--language",
                choices=["en", "it"],
                default="en",
                help="Choice prompt language. Select it for the original Italian study.",
            )
        c.add_argument("--origin", help="Loopback origin, e.g. http://127.0.0.1:1234")
        c.add_argument("--key-env", help="Environment variable holding the local API key")
        c.add_argument("--threads", type=int, default=6)
        c.add_argument("--timeout", type=float, default=120)
        if name in ("ask", "calibrate", "evaluate"):
            c.add_argument("--strategy", choices=STRATEGIES, default="bounded")
        if name in ("ask", "evaluate", "lab"):
            c.add_argument("--profile", type=Path)
        if name == "ask":
            c.add_argument("--question", required=True)
            c.add_argument("--options", nargs="+", required=True)
            c.add_argument("--threshold", type=float, default=0.70)
        elif name == "extract":
            c.add_argument("--document", type=Path, required=True)
            c.add_argument("--anchor", required=True)
            c.add_argument("--pattern", default=r"[A-Z]{2}-[0-9]{4}")
            c.add_argument("--max-attempts", type=int, default=2)
            c.add_argument("--policy", choices=("confirmed", "rules", "copy"), default="rules")
        elif name == "lab":
            c.add_argument("--no-browser", action="store_true")
        else:
            c.add_argument("--data", type=Path, required=True)
            if name == "calibrate":
                c.add_argument("--out", type=Path, required=True)
    return p


def run(a):
    if a.command == "demo":
        # Explicit simulator, not included in empirical results.
        scorer = lambda q, opts: "ABCD"[opts.index("Rome")]
        decision = bounded(
            scorer, "What is the capital of Italy?", ["Milan", "Rome", "Bari", "Naples"]
        )
        return dict(
            simulation=True,
            answer=decision.answer,
            used=decision.used,
            saved=decision.saved,
        )
    if a.command == "extract":
        if a.policy == "rules":
            from .checks import Field
            from .evidence import status

            return asdict(
                status(Field(a.document.read_text(encoding="utf-8-sig"), a.anchor, a.pattern))
            )
        if not a.model:
            raise ValueError("Specify --model for this policy")
    profile = Calibration.load(a.profile) if getattr(a, "profile", None) else None
    with Session(
        a.model,
        a.backend,
        a.origin,
        a.threads,
        a.timeout,
        a.key_env,
        language=getattr(a, "language", "en"),
    ) as session:
        if a.command == "lab":
            from .lab import serve

            return serve(session, profile, not a.no_browser)
        if a.command == "ask":
            return session.ask(a.question, a.options, a.strategy, profile, a.threshold)
        if a.command == "extract":
            return asdict(
                session.extract(
                    a.document.read_text(encoding="utf-8-sig"),
                    a.anchor,
                    a.pattern,
                    a.max_attempts,
                    a.policy,
                )
            )
        return study(session, a.data, a.strategy, profile, getattr(a, "out", None))


def main():
    p = parser()
    try:
        result = run(p.parse_args())
        if result is not None:
            print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, TypeError, KeyError, OSError, BackendError, ImportError) as err:
        p.exit(2, f"hexaprism: {err}\n")
    except KeyboardInterrupt:
        p.exit(130, "Stopped.\n")
