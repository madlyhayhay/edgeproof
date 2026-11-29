"""Strategy registry: the built-ins plus any .py files in your strategy folder."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

from ..strategy import Strategy
from .builtin import BUILTIN


def load_file(path: str | Path) -> list[type[Strategy]]:
    """Import a Python file and return every Strategy subclass defined in it."""
    path = Path(path)
    mod_name = f"edgeproof_user_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return [obj for _, obj in inspect.getmembers(module, inspect.isclass)
            if issubclass(obj, Strategy) and obj is not Strategy
            and obj.__module__ == module.__name__]


def available(folders: list[str | Path] | None = None) -> tuple[dict[str, type[Strategy]], list[str]]:
    """All strategies by display name, plus any errors hit while loading user files."""
    found: dict[str, type[Strategy]] = {cls.name: cls for cls in BUILTIN}
    errors: list[str] = []
    for folder in folders or []:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.py")):
            if f.name.startswith("_"):
                continue
            try:
                for cls in load_file(f):
                    found[f"{cls.name}  [{f.name}]"] = cls
            except Exception as exc:  # noqa: BLE001 - report, don't crash the app
                errors.append(f"{f.name}: {type(exc).__name__}: {exc}")
    return found, errors


__all__ = ["BUILTIN", "available", "load_file"]
