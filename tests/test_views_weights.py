"""Where the package finds a model's checkpoint when no path is given (percept/views/weights.py): the folder $PERCEPT_WEIGHTS names, else `weights/` at the repository's root, so that no default
names one machine's folder."""
from __future__ import annotations

from pathlib import Path

from percept.views import weights as WG


def test_the_environment_variable_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("PERCEPT_WEIGHTS", str(tmp_path))
    assert WG.checkpoint(WG.SAM3) == tmp_path / "sam3.pt"


def test_without_it_the_repository_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("PERCEPT_WEIGHTS", raising=False)
    monkeypatch.setattr(WG, "ROOT", tmp_path)
    (tmp_path / "weights").mkdir()
    assert WG.checkpoint(WG.SAM21) == tmp_path / "weights" / "sam2.1_hiera_large.pt"


def test_the_writers_and_the_watch_take_their_default_from_here(monkeypatch, tmp_path):
    from percept.views import proposer
    monkeypatch.setenv("PERCEPT_WEIGHTS", str(tmp_path))
    assert Path(proposer.default_checkpoint("sam3")) == tmp_path / "sam3.pt"
    assert Path(proposer.default_checkpoint("sam21")) == tmp_path / "sam2.1_hiera_large.pt"
