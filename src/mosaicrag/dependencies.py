"""Load runtime integrations when their stages are initialized."""

from importlib import import_module
from types import ModuleType


class MissingDependencyError(RuntimeError):
    """A required runtime dependency is unavailable."""


def require_module(name: str, install_hint: str | None = None) -> ModuleType:
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        message = install_hint or f"Install the {name} dependency to use this stage."
        raise MissingDependencyError(message) from exc


def build_spacy_import() -> ModuleType:
    return require_module("spacy", "spaCy is required for sentence splitting.")
