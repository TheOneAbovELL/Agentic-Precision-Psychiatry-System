"""Safe file-name components for request-controlled identifiers (subject ids, output names)."""
from __future__ import annotations

import re

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class UnsafeNameError(ValueError):
    pass


def safe_name(value: str, what: str = "name") -> str:
    """Return ``value`` if it is a plain file-name component; raise otherwise (no separators, no '..')."""
    if not isinstance(value, str) or not SAFE_NAME.match(value) or ".." in value:
        raise UnsafeNameError(f"{what} {value!r} must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}} and contain no '..'")
    return value
