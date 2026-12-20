"""An integration smoke test. Not an accuracy benchmark."""

import argparse
import json

from hexaprism.bounded import bounded
from hexaprism.chat import LocalChat
from hexaprism.checks import Field


def test(chat):
    result = bounded(
        chat.vote,
        "Qual è la capitale d'Italia?",
        ["Torino", "Roma", "Napoli", "Bologna"],
    )
    task = Field("Inverter 4 | active VR-4072\nInverter 2 | active CM-1708", "Inverter 2")
    response = task.extract(lambda s, u: chat(s, u, json_mode=True, max_tokens=60))
    return dict(
        adapter=chat.backend,
        model=chat.model,
        votes=[v.choice for v in result.views],
        winner=result.answer,
        choice_correct=result.index == 1,
        extraction=response.value,
        extraction_correct=response.accepted and response.value["value"] == "CM-1708",
        attempts=response.attempts,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["ollama", "openai"])
    ap.add_argument("origin")
    ap.add_argument("model")
    a = ap.parse_args()
    print(json.dumps(test(LocalChat(a.model, a.backend, a.origin, language="it"))))
