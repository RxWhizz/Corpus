"""The pip package must stay in step with the application's requirements."""

import importlib
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # Python 3.11+

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pyproject():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_dependencies_match_requirements(pyproject):
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    assert set(pyproject["project"]["dependencies"]) <= requirements


def test_entry_points_resolve(pyproject):
    for target in pyproject["project"]["scripts"].values():
        module, function = target.split(":")
        assert callable(getattr(importlib.import_module(module), function))


def test_cli_reports_corpus_errors_as_json(monkeypatch, capsys):
    import measurement_modes
    from corpus.errors import CorpusError

    def broken():
        raise CorpusError("no scale")

    monkeypatch.setattr(measurement_modes, "main", broken)
    with pytest.raises(SystemExit) as exit_info:
        measurement_modes.cli()
    assert exit_info.value.code == 1
    assert '"no scale"' in capsys.readouterr().out
