"""Shared interface for local tools. No user messages are written to disk by default."""

import hashlib
import json
from pathlib import Path

from .bounded import bounded
from .calibration import fit, key
from .chat import Incomplete, LocalChat
from .checks import Field
from .choices import LETTERS, choose, validate
from .gguf import ChatMLScorer

STRATEGIES = ("single", "adaptive", "balanced", "probability", "bounded")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Session:
    def __init__(
        self,
        model,
        backend="ollama",
        origin=None,
        threads=6,
        timeout=120,
        key_env=None,
        language="en",
    ):
        self.language = language
        self.backend = backend
        self.chat = None
        if backend == "gguf":
            self.identity = "gguf:" + file_hash(model)
            self.scorer = ChatMLScorer(model, threads=threads, language=language)
        else:
            if model.lower().endswith((":cloud", "-cloud")):
                raise ValueError("Choose a local model")
            self.chat = LocalChat(model, backend, origin, timeout, key_env, language=language)
            self.identity = f"{backend}:{self.chat.origin}:{model}"
            self.scorer = self.chat.vote

    def close(self):
        if self.backend == "gguf":
            self.scorer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def signature(self, strategy, count):
        return f"hexaprism/1.0/{self.language}1/{self.identity}/{strategy}/{count}"

    def ask(self, q, options, strategy="bounded", profile=None, threshold=0.7):
        q, options = validate(q, options)
        identity = self.signature(strategy, len(options))
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between zero and one")
        if profile and profile.identity != identity:
            raise ValueError("Mismatched calibration profile")
        if strategy in ("probability", "bounded"):
            d = bounded(self.scorer, q, options, early=strategy == "bounded")
            support = d.margin_lower_bound
            kind = "margin_lower_bound"
        else:
            d = choose(self.scorer, q, options, strategy=strategy)
            support = d.support
            kind = "label_share" if d.views[0].kind == "vote" else "softmax"
        conf = profile.predict(support, identity) if profile else None
        return dict(
            answer=d.answer,
            label=d.label,
            strategy=strategy,
            calls=len(d.views),
            support=support,
            support_kind=kind,
            confidence=conf,
            tied=d.tied,
            review=True if d.tied else (None if conf is None else conf < threshold),
            seen_in_fit=key(q) in profile.training if profile else None,
            model_ms=sum(v.ms for v in d.views),
            votes=[LETTERS[v.choice] for v in d.views],
        )

    def generate(self, system, user):
        if self.chat:
            return self.chat(system, user, json_mode=True, max_tokens=96)
        if any(x in (system + user) for x in ("<|", "|>")):
            raise ValueError("Reserved delimiter")
        from .gguf import chatml

        raw = self.scorer.model.create_completion(
            prompt=chatml(system, user),
            temperature=0,
            max_tokens=96,
            stop=["<|im_end|>"],
        )
        first = raw["choices"][0]
        if first.get("finish_reason") == "length":
            raise Incomplete("Truncated generation")
        return first["text"].strip()

    def extract(
        self,
        document,
        anchor,
        pattern=r"[A-Z]{2}-[0-9]{4}",
        max_attempts=2,
        policy="rules",
    ):
        from .evidence import confirmed, status

        field = Field(document, anchor, pattern)
        if policy == "rules":
            return status(field)
        if policy == "confirmed":
            return confirmed(field, self.generate, max_attempts=max_attempts)
        if policy == "copy":
            return field.extract(self.generate, max_attempts=max_attempts)
        raise ValueError("Invalid extraction policy")


def cases(path, profile=None):
    seen = set()
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        q, opts = validate(row["question"], row["options"])
        g = row["gold"]
        if not isinstance(g, str) or len(g) != 1 or g not in LETTERS[: len(opts)]:
            raise ValueError(f"Bad gold letter at line {i}")
        k = key(q)
        if k in seen:
            raise ValueError(f"Duplicate question at line {i}")
        if profile and k in profile.training:
            raise ValueError(f"Calibration overlap at line {i}")
        seen.add(k)
        rows.append((q, opts, g, k))
    if not rows:
        raise ValueError("Empty dataset")
    return rows


def study(session, data, strategy, profile=None, save_profile=None):
    if profile and save_profile:
        raise ValueError("Fit and evaluate separately")
    rows = cases(data, profile)
    counts = {len(opts) for _, opts, _, _ in rows}
    if (profile or save_profile) and len(counts) != 1:
        raise ValueError("A profile requires a fixed number of options")
    if save_profile and Path(save_profile).exists():
        raise FileExistsError("Choose a new profile file")
    pairs = []
    hits = base = gain = loss = calls = 0
    elapsed = 0.0
    probs = []
    for q, opts, g, _ in rows:
        rec = session.ask(q, opts, strategy, profile)
        ok = rec["label"] == g
        ref = rec["votes"][0] == g
        base += ref
        hits += ok
        gain += ok and not ref
        loss += ref and not ok
        calls += rec["calls"]
        elapsed += rec["model_ms"]
        pairs.append((rec["support"], ok))
        if profile:
            probs.append((rec["confidence"] - ok) ** 2)
    if save_profile:
        fit(pairs, session.signature(strategy, next(iter(counts))), [r[3] for r in rows]).save(
            save_profile
        )
    n = len(pairs)
    return dict(
        n=n,
        role="calibration" if save_profile else "evaluation",
        single_hits=base,
        hits=hits,
        accuracy=hits / n,
        gains=gain,
        losses=loss,
        calls=calls,
        mean_model_ms=elapsed / n,
        calibrated_brier=sum(probs) / n if probs else None,
    )
