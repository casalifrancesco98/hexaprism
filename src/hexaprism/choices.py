"""Position-balanced inference. Callbacks see the item, never its reference answer."""

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Callable, Sequence

LETTERS = "ABCDEFGH"
Score = Callable[[str, tuple[str, ...]], Sequence[float] | str]


@dataclass(frozen=True)
class View:
    shift: int
    scores: tuple[float, ...]
    choice: int
    kind: str
    ms: float


@dataclass(frozen=True)
class Decision:
    index: int
    answer: str
    support: float
    agreement: float
    tied: bool
    views: tuple[View, ...]
    scores: tuple[float, ...]

    @property
    def calls(self):
        return len(self.views)

    @property
    def label(self):
        return LETTERS[self.index]


def validate(question, options):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing question")
    if (
        isinstance(options, (str, bytes))
        or not isinstance(options, (tuple, list))
        or not 2 <= len(options) <= len(LETTERS)
    ):
        raise ValueError("Expected 2 to 8 alternatives")
    if any(not isinstance(s, str) or not s.strip() for s in options):
        raise ValueError("Empty option")
    opts = tuple(s.strip() for s in options)
    if len(set(opts)) != len(opts):
        raise ValueError("Duplicate options")
    return question.strip(), opts


def softmax(z):
    peak = max(z)
    p = [math.exp(x - peak) for x in z]
    # Rotating identical logits must not turn a tie into a positional preference.
    total = math.fsum(p)
    return tuple(x / total for x in p)


def one_view(scorer, question, opts, shift):
    n = len(opts)
    start = perf_counter()
    raw = scorer(question, opts[shift:] + opts[:shift])
    elapsed = (perf_counter() - start) * 1000
    if isinstance(raw, str):
        label = raw.strip().upper()
        if len(label) != 1 or label not in LETTERS[:n]:
            raise ValueError("Model did not return one valid label")
        z = tuple(float(k == label) for k in LETTERS[:n])
        kind = "vote"
    else:
        z = tuple(float(x) for x in raw)
        if len(z) != n or not all(math.isfinite(x) and abs(x) < 1e30 for x in z):
            raise ValueError("Expected finite logits for every option")
        kind = "logit"
    pos = z.index(max(z))
    aligned = z[-shift:] + z[:-shift] if shift else z
    return View(shift, aligned, (pos + shift) % n, kind, elapsed)


def combine(options, views):
    """Align before aggregating. Probabilities are never treated as measured correctness."""
    if not views:
        raise ValueError("No views")
    n = len(options)
    kind = views[0].kind
    if kind not in ("vote", "logit") or any(
        v.kind != kind or len(v.scores) != n for v in views
    ):
        raise ValueError("Incompatible views")
    scores = tuple(math.fsum(v.scores[k] for v in views) / len(views) for k in range(n))
    finalists = [i for i, x in enumerate(scores) if x == max(scores)]
    pick = (
        views[0].choice if len(views) == 1 else min(finalists, key=lambda i: options[i])
    )
    agreement = sum(v.choice == pick for v in views) / len(views)
    support = softmax(scores)[pick] if kind == "logit" else agreement
    return Decision(
        pick,
        options[pick],
        support,
        agreement,
        len(finalists) > 1,
        tuple(views),
        scores,
    )


def choose(
    scorer: Score, question: str, options: Sequence[str], *, strategy: str = "balanced"
) -> Decision:
    """single uses one call, adaptive stops on agreement of the first two, balanced uses all shifts."""
    question, opts = validate(question, options)
    if strategy not in ("balanced", "adaptive", "single"):
        raise ValueError("Unknown strategy")
    views = []
    for shift in range(len(opts)):
        views.append(one_view(scorer, question, opts, shift))
        if strategy == "single":
            break
        if (
            strategy == "adaptive"
            and len(views) == 2
            and views[0].choice == views[1].choice
        ):
            break
    return combine(opts, views)
