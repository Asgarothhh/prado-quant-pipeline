import ast
import importlib
import inspect
import pkgutil
import re
from pathlib import Path

import pytest

import quantfalcon

_ROOT = Path(__file__).resolve().parents[1]
_API = (_ROOT / "docs" / "API.md").read_text(encoding="utf-8")
_MODULES = [item.name for item in pkgutil.iter_modules(quantfalcon.__path__) if not item.name.startswith("_")]


@pytest.mark.parametrize("name", _MODULES)
def test_public_module_imports_and_has_documentation(name):
    module = importlib.import_module(f"quantfalcon.{name}")
    section = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", _API, re.M | re.S)
    assert section is not None, f"Missing API section for {name}"
    members = getattr(module, "__all__", None)
    if members is None:
        members = [
            key for key, value in vars(module).items()
            if not key.startswith("_") and getattr(value, "__module__", None) == module.__name__
        ]
    for member in members:
        value = getattr(module, member)
        if inspect.isfunction(value) or inspect.isclass(value):
            assert re.search(rf"`{re.escape(member)}(?:`|\(|\.)", section.group(1)), f"Missing {name}.{member}"
            assert value.__doc__, f"Missing docstring for {name}.{member}"


@pytest.mark.parametrize("filename", ["README.md", "docs/API.md", "docs/BINANCE.md"])
def test_documented_python_blocks_parse(filename):
    content = (_ROOT / filename).read_text(encoding="utf-8")
    for block in re.findall(r"^```python\n(.*?)^```", content, re.M | re.S):
        ast.parse(block, filename=filename)
