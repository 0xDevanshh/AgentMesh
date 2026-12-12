"""Smoke test: every module in the app package imports cleanly."""

import importlib
import pkgutil

import app


def test_all_app_modules_import() -> None:
    names = [m.name for m in pkgutil.walk_packages(app.__path__, prefix="app.")]
    assert names, "expected app submodules"
    for name in names:
        importlib.import_module(name)
