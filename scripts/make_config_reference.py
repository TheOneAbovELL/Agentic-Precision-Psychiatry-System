"""Write docs/config_reference.md: every config option from the Pydantic schema (name, type, default, note)."""
from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from qeeg_pipeline.config import schema
from qeeg_pipeline.paths import REPO_ROOT


def _type_name(t) -> str:
    if get_origin(t) is None:
        return getattr(t, "__name__", str(t)).replace("NoneType", "null")
    args = ", ".join(_type_name(a) for a in get_args(t))
    origin = get_origin(t)
    name = getattr(origin, "__name__", str(origin))
    return f"{args}" if name in ("UnionType", "Union") else f"{name}[{args}]"


def _comments(cls: type[BaseModel]) -> dict[str, str]:
    """Trailing '# ...' comments on field lines, used as the note column."""
    out = {}
    try:
        src = inspect.getsource(cls)
    except OSError:
        return out
    for line in src.splitlines():
        m = re.match(r"\s+(\w+)\s*:.*?#\s*(.+)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def walk(cls: type[BaseModel], prefix: str, rows: list[str]) -> None:
    notes = _comments(cls)
    for name, f in cls.model_fields.items():
        t = f.annotation
        sub = None
        for cand in [t] + list(get_args(t)):
            if inspect.isclass(cand) and issubclass(cand, BaseModel):
                sub = cand
        if sub is not None and get_origin(t) not in (list, dict):
            walk(sub, f"{prefix}{name}.", rows)
            continue
        default = f.default
        if default is PydanticUndefined:
            default_s = "**required**"
        elif f.default_factory is not None:
            default_s = "(factory)"
        else:
            default_s = f"`{default!r}`"
        rows.append(f"| `{prefix}{name}` | {_type_name(t)} | {default_s} | {notes.get(name, '')} |")


def main() -> None:
    rows = ["# Configuration reference", "",
            "Generated from `src/qeeg_pipeline/config/schema.py` by `scripts/make_config_reference.py`. Base values live in",
            "`configs/*.yaml`; the `synthetic_dev` profile overrides the development-only values. See `docs/configuration.md`.",
            "", "| key | type | code default | note |", "|---|---|---|---|"]
    for stage in schema.STAGES:
        model = schema.ProjectConfig.model_fields[stage].annotation
        for cand in [model] + list(get_args(model)):
            if inspect.isclass(cand) and issubclass(cand, BaseModel):
                model = cand
        walk(model, f"{stage}.", rows)
    out = REPO_ROOT / "docs" / "config_reference.md"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(REPO_ROOT), "with", sum(1 for r in rows if r.startswith("| `")), "options")


if __name__ == "__main__":
    main()
