"""Round 6 review: every error class a module of nacra.core raises lives in nacra.core.errors
(AGENTS.md: "Errors are the classes in nacra.core.errors"); TokenSourceError and
EmptyTokenVariable were defined in nacra.core.config."""

from __future__ import annotations

import inspect

import nacra.core.config as config
import nacra.core.errors as errors
from nacra.core.errors import NacraError


def test_the_token_source_errors_live_in_core_errors() -> None:
    for name in ("TokenSourceError", "EmptyTokenVariable"):
        cls = getattr(errors, name)
        assert cls.__module__ == "nacra.core.errors" and name in errors.__all__
        assert getattr(config, name) is cls  # still importable from the config module
    assert errors.TokenSourceError.code == "usage" and issubclass(
        errors.EmptyTokenVariable, errors.TokenSourceError
    )


def test_no_core_module_defines_an_error_class_of_its_own() -> None:
    import pkgutil

    import nacra.core

    for info in pkgutil.iter_modules(nacra.core.__path__):
        module = __import__(f"nacra.core.{info.name}", fromlist=["_"])
        own = [
            name
            for name, obj in vars(module).items()
            if inspect.isclass(obj) and issubclass(obj, NacraError) and obj.__module__ == module.__name__
        ]
        assert module is errors or own == [], (module.__name__, own)
