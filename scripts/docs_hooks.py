"""MkDocs hooks: fill configuration tables from the settings models."""

from __future__ import annotations

import re
import typing
from enum import Enum
from typing import Any

from streamlens import config


def _type(annotation: Any) -> str:
    if typing.get_origin(annotation) is typing.Literal:
        return ", ".join(f"`{value}`" for value in typing.get_args(annotation))
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return ", ".join(f"`{member.value}`" for member in annotation)
    text = str(annotation) if typing.get_args(annotation) else annotation.__name__
    return text.replace("tuple[str, ...]", "list of strings").replace(" | ", " or ")


def _default(value: Any) -> str:
    if value in (None, ()):
        return "-"
    if isinstance(value, bool):
        return f"`{str(value).lower()}`"
    return f"`{value.value if isinstance(value, Enum) else value}`"


def _table(match: re.Match[str]) -> str:
    rows = ["| Setting | Type | Default | Meaning |", "|---|---|---|---|"]
    for name, field in getattr(config, match[1]).model_fields.items():
        cells = (f"`{name}`", _type(field.annotation), _default(field.default), field.description)
        rows.append("| " + " | ".join(str(cell or "") for cell in cells) + " |")
    return "\n".join(rows)


def on_page_markdown(markdown: str, **_: Any) -> str:
    return re.sub(r"<!-- table: (\w+) -->", _table, markdown)
