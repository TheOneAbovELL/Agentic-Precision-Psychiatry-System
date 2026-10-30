"""Render ``docs/config_reference.md``: every configuration option from the Pydantic schema (key, type, code
default, the trailing comment on the field line as the note). Written by ``scripts/gen_docs.py``."""
from __future__ import annotations

import inspect
import re
from typing import Any, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from qeeg_pipeline.config import schema


def _type_name(t: Any) -> str:
    if get_origin(t) is None:
        return getattr(t, "__name__", str(t)).replace("NoneType", "null")
    args = ", ".join(_type_name(a) for a in get_args(t))
    origin = get_origin(t)
    name = getattr(origin, "__name__", str(origin))
    return f"{args}" if name in ("UnionType", "Union") else f"{name}[{args}]"


def _comments(cls: type[BaseModel]) -> dict[str, str]:
    """Trailing '# ...' comments on field lines, used as the note column."""
    out: dict[str, str] = {}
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


def config_reference_markdown() -> str:
    rows = ["# Configuration reference", "",
            "Generated from `src/qeeg_pipeline/config/schema.py` by `scripts/gen_docs.py`. Base values live in",
            "`configs/*.yaml`; profiles in `configs/profiles/` override them. See `docs/configuration.md`.",
            "", "| key | type | code default | note |", "|---|---|---|---|"]
    for stage in schema.STAGES:
        model: Any = schema.ProjectConfig.model_fields[stage].annotation
        for cand in [model, *get_args(model)]:
            if inspect.isclass(cand) and issubclass(cand, BaseModel):
                model = cand
        walk(model, f"{stage}.", rows)
    return "\n".join(rows) + "\n"
