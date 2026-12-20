"""A small, explicit example contract for structured service logs, not arbitrary prose."""

import re

from .checks import Checked, Field

LIVE = r"(?:active|current|now|in service|attivo|attiva|corrente|ora|in servizio)"
OLD = r"(?:obsolete|previously|old|legacy|dismesso|dismessa|precedente|prima)"
LINK = r"(?:\s+|\s*[:=]\s*)"


def status(field: Field) -> Checked:
    """Accept only a unique explicit active identifier in fully parsed, anchored cells."""

    def review(msg):
        return Checked(False, None, 0, (msg,))

    lines = field.lines()
    if len(lines) != 1:
        return review("Missing or repeated anchor.")
    n, line = lines[0]
    cells = [s.strip() for s in re.split(r"[|;,]", line)]
    if not cells or cells[0] != field.anchor or len(cells) < 2:
        return review("Use anchor | status code.")
    live = []
    old = []
    for cell in cells[1:]:
        found = False
        for marker, group in ((LIVE, live), (OLD, old)):
            value = rf"(?P<code>{field.pattern})"
            for grammar in (
                rf"(?i:{marker}){LINK}{value}",
                rf"{value}{LINK}(?i:{marker})",
            ):
                m = re.fullmatch(grammar, cell)
                if m:
                    group.append(m["code"])
                    found = True
                    break
            if found:
                break
        if not found:
            return review("Unknown status clause. Check the original line.")
    if len(live) != 1 or not live[0] or live[0] in old:
        return review("No unique active value.")
    return Checked(True, {"value": live[0], "line": n}, 0, ())


def confirmed(field, generate, *, max_attempts=2):
    """Require agreement of a model with the independent explicit-status rule."""
    evidence = status(field)
    if not evidence.accepted:
        return evidence
    from .checks import Reject, checked

    def verify(raw):
        result = field.validate(raw)
        if result != evidence.value:
            raise Reject("The value must have explicit active status.")
        return result

    _, line = field.lines()[0]
    prompt = line[len(field.anchor) :].lstrip(" |;,")
    system = 'Copy the currently active code in this record. Ignore old codes. Output one JSON object with the key "value".'
    return checked(generate, system, prompt, verify, max_attempts=max_attempts)
