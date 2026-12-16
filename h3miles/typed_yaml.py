"""Load YAML into nested dataclasses; unknown keys and wrong types are errors, not silent defaults."""

from __future__ import annotations

import dataclasses
import types
import typing
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


def load(cls: type[T], path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> T:  # noqa: UP047
    raw: dict[str, Any] = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    for key, value in (overrides or {}).items():
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return build(cls, raw, "")


def to_dict(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def build(cls: type, raw: dict, where: str) -> Any:
    if not isinstance(raw, dict):
        raise TypeError(f"{where or 'config'} must be a mapping, got {type(raw).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise KeyError(f"unknown keys under {where or '<root>'}: {sorted(unknown)}")
    kwargs = {
        f.name: _coerce(hints[f.name], raw[f.name], f"{where}.{f.name}".lstrip("."))
        for f in dataclasses.fields(cls)
        if f.name in raw
    }
    return cls(**kwargs)


def _coerce(hint: Any, value: Any, where: str) -> Any:
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if dataclasses.is_dataclass(hint):
        return build(hint, value or {}, where)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        return _coerce([a for a in args if a is not type(None)][0], value, where)
    if origin is list:
        value = [value] if isinstance(value, str) else (value or [])
        return [_coerce(args[0], v, where) for v in value]
    if origin is dict:
        return {k: _coerce(args[1], v, where) for k, v in (value or {}).items()}
    if hint is float:
        if isinstance(value, bool):
            raise TypeError(f"{where}: expected float, got bool")
        try:
            return float(value)  # YAML 1.1 reads "3e-5" as a string
        except (TypeError, ValueError):
            raise TypeError(f"{where}: expected float, got {value!r}") from None
    if hint is int:
        if isinstance(value, bool) or not (isinstance(value, int) or isinstance(value, float) and value.is_integer()):
            raise TypeError(f"{where}: expected int, got {value!r}")
        return int(value)
    if hint in (str, bool) and not isinstance(value, hint):
        raise TypeError(f"{where}: expected {hint.__name__}, got {value!r}")
    return value
