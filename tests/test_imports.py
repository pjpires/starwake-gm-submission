"""Smoke test for the project packages."""

from importlib import import_module


def test_packages_import() -> None:
    import_module("agents")
    import_module("starwake")
