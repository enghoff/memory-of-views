"""The MultiScan reader's token (experiments/fresh_rows/remote_zip.py): it runs without the project's credential
helper, reads the token a caller sets or HF_TOKEN or huggingface_hub's saved login, in that order, and its refusal
names where to put the token without echoing any value."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "experiments" / "fresh_rows" / "remote_zip.py"


def fresh_module(monkeypatch):
    """remote_zip loaded anew with no `credentials` module importable (as in a copy without the project's helper)."""
    monkeypatch.setitem(sys.modules, "credentials", None)        # `import credentials` now raises ImportError
    spec = importlib.util.spec_from_file_location("remote_zip_fresh", HERE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_imports_without_the_project_credential_helper(monkeypatch):
    RZ = fresh_module(monkeypatch)
    assert callable(RZ.token)


def test_token_order_caller_then_environment_then_saved_login(monkeypatch):
    RZ = fresh_module(monkeypatch)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "saved-login")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert RZ.token() == "saved-login"
    monkeypatch.setenv("HF_TOKEN", " from-env \n")
    assert RZ.token() == "from-env"
    monkeypatch.setattr(RZ, "TOKEN", "from-caller")
    assert RZ.token() == "from-caller"


def test_refusal_names_the_variable_and_echoes_nothing(monkeypatch):
    RZ = fresh_module(monkeypatch)
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError) as e:
        RZ.token()
    assert "HF_TOKEN" in str(e.value)
