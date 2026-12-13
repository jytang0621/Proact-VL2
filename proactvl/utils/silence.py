"""Shared silence rule for model outputs and reference text."""
import re

from proactvl.utils.constants import DEFAULT_SILENCE_TEXT

_ELLIPSIS_ONLY = re.compile(r"[\s.…]*")


def is_silent_text(text) -> bool:
    """A step is silent if, after stripping, it is empty, starts with
    ``[SILENT]``, or consists only of an ellipsis."""
    s = str(text or "").strip()
    return (
        not s
        or s.startswith(DEFAULT_SILENCE_TEXT)
        or _ELLIPSIS_ONLY.fullmatch(s) is not None
    )
