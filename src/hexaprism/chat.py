"""Small non-streaming adapters for local chat servers. No cloud fallback."""

import http.client
import json
import math
import os
from dataclasses import dataclass
from urllib.parse import urlsplit

from .checks import Reject
from .gguf import messages


class BackendError(RuntimeError):
    """The selected local backend could not produce a complete answer."""


class Incomplete(BackendError, Reject):
    """An incomplete generation. A checked request may retry within budget."""


@dataclass(frozen=True)
class LocalChat:
    """Pass the origin, without an API suffix. Only loopback addresses are supported."""

    model: str
    backend: str = "ollama"
    origin: str | None = None
    timeout: float = 120.0
    key_env: str | None = None
    language: str = "en"

    def __post_init__(self):
        if self.language not in ("en", "it"):
            raise ValueError("Unsupported choice prompt language")
        if self.backend not in ("ollama", "openai"):
            raise ValueError("Unknown backend")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Specify a model")
        if not (math.isfinite(self.timeout) and self.timeout > 0):
            raise ValueError("Invalid timeout")
        origin = self.origin or (
            "http://127.0.0.1:11434" if self.backend == "ollama" else "http://127.0.0.1:8080"
        )
        p = urlsplit(origin)
        if (
            p.scheme != "http"
            or p.hostname not in ("localhost", "127.0.0.1", "::1")
            or p.username is not None
            or p.password is not None
            or p.query
            or p.fragment
            or p.path not in ("", "/")
            or not p.port
        ):
            raise ValueError(
                "Expected a loopback HTTP origin with explicit port, no path or credentials"
            )
        object.__setattr__(self, "origin", origin.rstrip("/"))

    def __call__(
        self, system: str, user: str, *, max_tokens: int = 256, json_mode: bool = False
    ) -> str:
        if not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("Invalid token limit")
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.backend == "ollama":
            path = "/api/chat"
            payload["options"] = {"temperature": 0, "num_predict": max_tokens}
            if json_mode:
                payload["format"] = "json"
        else:
            path = "/v1/chat/completions"
            payload.update(temperature=0, max_tokens=max_tokens)
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.key_env:
            token = os.getenv(self.key_env)
            if not token:
                raise ValueError("Missing local API token in environment")
            headers["Authorization"] = "Bearer " + token
        parts = urlsplit(self.origin)
        host = "127.0.0.1" if parts.hostname == "localhost" else parts.hostname
        con = http.client.HTTPConnection(host, parts.port, timeout=self.timeout)
        try:
            con.request(
                "POST",
                path,
                body=json.dumps(payload, ensure_ascii=False).encode(),
                headers=headers,
            )
            res = con.getresponse()
            if res.status != 200:
                raise BackendError(
                    f"{self.backend} returned HTTP {res.status}. Check the model, port and format."
                )
            body = res.read(4194305)
            if len(body) > 4194304:
                raise BackendError("Response exceeds the 4 MiB limit")
            raw = json.loads(body)
            if self.backend == "ollama":
                if raw.get("done") is not True or raw.get("done_reason") == "length":
                    raise Incomplete("Incomplete Ollama response")
                text = raw["message"]["content"]
            else:
                first = raw["choices"][0]
                if first.get("finish_reason") not in (None, "stop"):
                    raise Incomplete("Incomplete or non-text completion")
                text = first["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise BackendError("Empty content")
            return text.strip()
        except Incomplete:
            raise
        except (OSError, http.client.HTTPException) as e:
            raise BackendError("Local request failed. Check the server and timeout.") from e
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as e:
            raise BackendError("Unexpected server response") from e
        finally:
            con.close()

    def vote(self, question, options):
        """Strict one-label output. Never guess a label from a rationale."""
        system, user = messages(question, options, self.language)
        return parse_vote(self(system, user, max_tokens=32), options)


def parse_vote(raw, options):
    """Allow a letter or a label followed by its exact option. Do not infer a vote from free text."""
    import re

    from .choices import LETTERS

    text = raw.strip()
    m = re.fullmatch(r"([A-Ha-h])(?:[.)]\s*(.*))?", text, re.DOTALL)
    if m:
        label = m[1].upper()
        if label in LETTERS[: len(options)] and (not m[2] or m[2] == options[LETTERS.index(label)]):
            return label
    raise BackendError("Expected one label or a label followed by its exact option.")
