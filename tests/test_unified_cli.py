"""The ``corpus`` command: no questions, clean stdout, exit codes that mean something."""

import json
import subprocess
import sys

import pytest
from agent_helpers import IMAGES, ROOT, SPHERES

from corpus.cli import build_parser, main

SCALE = ["--scale", "100", "--manual-scale-px", "100"]
OPTIONS = [*SCALE, "--shape-preset", "spheres", "--mode", "both", "--core-radius-nm", "5", "40", "--outer-radius-nm", "30", "90"]


def run_json(capsys, *arguments):
    """Exit code and JSON document of one call. Fails if stdout holds anything else."""
    code = main([*map(str, arguments), "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_analyze_then_reuse_the_run(tmp_path, capsys):
    code, data = run_json(capsys, "analyze", "--image", SPHERES, *OPTIONS, "--output-dir", tmp_path, "--format", "json,csv,jpg")
    assert (code, data["particle_count"]) == (0, 4)
    assert {entry["kind"] for entry in data["artifacts"]} >= {"annotated_image", "measurements_table", "summary"}
    assert not any(entry["kind"] == "mask" for entry in data["artifacts"])
    run = ["--run", data["run_id"], "--output-dir", tmp_path]
    assert run_json(capsys, "count", *run, "--min-diameter", "100")[1]["particle_count"] == 3
    assert run_json(capsys, "stats", *run)[1]["pooled"]["core_diameter"]["mean"] == pytest.approx(39.5)
    assert len(run_json(capsys, "results", *run, "--limit", "2")[1]["measurements"]) == 2
    code, exported = run_json(capsys, "export", "--run", data["run_dir"], "--format", "coco,zip")
    assert code == 0
    assert len(exported["artifacts"]) == 2
    assert len(list(tmp_path.iterdir())) == 1  # nothing was analysed again


def test_text_output(tmp_path, capsys):
    assert main(["analyze", "--image", str(SPHERES), *OPTIONS, "--output-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Particles: 4" in out
    assert "Warning:" in out


def test_count_an_image_without_saving(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, data = run_json(capsys, "count", "--image", SPHERES, *OPTIONS)
    assert (code, data["particle_count"]) == (0, 4)
    assert list(tmp_path.iterdir()) == []


def test_missing_calibration_has_its_own_exit_code(capsys, tmp_path):
    code, data = run_json(capsys, "analyze", "--image", SPHERES, "--output-dir", tmp_path)
    assert code == 3
    assert data["ok"] is False
    assert data["error"]["code"] == "calibration_required"
    assert main(["analyze", "--image", str(SPHERES), "--output-dir", str(tmp_path)]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Hint:" in captured.err


@pytest.mark.parametrize(("arguments", "expected"), [
    (["analyze", "--image", "missing.png", *SCALE], 1),
    (["analyze", "--image", str(SPHERES), "--backend", "ai", "--model", "missing.pt", *SCALE], 5),
    (["models", "download", "corpus-v10"], 5),
    (["stats", "--run", "missing"], 1),
])
def test_exit_codes(arguments, expected, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run_json(capsys, *arguments)[0] == expected


def test_an_output_folder_that_cannot_be_created_is_explained(tmp_path, capsys):
    (tmp_path / "taken").write_text("a file, not a folder")
    code, data = run_json(capsys, "analyze", "--image", SPHERES, *OPTIONS, "--output-dir", tmp_path / "taken" / "runs")
    assert code == 1
    assert data["error"]["code"] == "export_failed"
    assert "taken" in data["error"]["message"]


def test_an_unexpected_error_is_still_one_json_document(capsys, monkeypatch):
    def fails(*_args, **_kwargs):
        raise ZeroDivisionError("secret detail")

    monkeypatch.setattr("corpus.api.inspect_image", fails)
    code, data = run_json(capsys, "inspect", "--image", SPHERES)
    assert (code, data["ok"], data["error"]["code"]) == (1, False, "internal_error")
    assert main(["inspect", "--image", str(SPHERES)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Error: Unexpected ZeroDivisionError" in captured.err


def test_wrong_command_line_is_exit_code_2():
    with pytest.raises(SystemExit) as caught:
        main(["analyze"])
    assert caught.value.code == 2


def test_partial_batch(tmp_path, capsys):
    (tmp_path / "broken.png").write_bytes(b"x")
    code = main(["batch", "--image", str(SPHERES), "--image", str(tmp_path / "broken.png"), *OPTIONS,
                 "--output-dir", str(tmp_path / "runs"), "--json"])
    captured = capsys.readouterr()
    assert code == 4
    assert json.loads(captured.out)["images"]["failed"] == 1
    assert "[1/2]" in captured.err


def test_batch_with_manifest(tmp_path, capsys):
    manifest = tmp_path / "calibration.csv"
    manifest.write_text("image,scale_nm,scale_px\ndemo_001_core_shell_spheres.png,100,100\n", encoding="utf-8")
    code, data = run_json(capsys, "batch", "--input-dir", IMAGES, "--manifest", manifest, "--pixel-units",
                          "--core-radius-px", "5", "40", "--output-dir", tmp_path / "runs", "--quiet")
    # The manifest calibrates one image, which contradicts --pixel-units, and only that one fails.
    assert code == 4
    assert data["images"] == {"total": 6, "analysed": 5, "failed": 1, "skipped": 0, "samples": None}


def test_info_and_models(capsys):
    assert "limitations" in run_json(capsys, "info")[1]
    assert run_json(capsys, "models", "list")[1]["models"][0]["id"] == "corpus-v10"
    code, data = run_json(capsys, "inspect", "--image", SPHERES)
    assert (code, data["scale_bar"]["candidates"][0]["width_px"]) == (0, 100)


def test_every_command_explains_itself():
    parser = build_parser()
    commands = next(action for action in parser._actions if getattr(action, "choices", None)).choices
    assert set(commands) == {"info", "inspect", "analyze", "batch", "count", "stats", "results", "export", "validate", "models", "mcp"}
    for name, command in commands.items():
        assert name == "mcp" or command.format_help()
    assert "exit codes" in parser.format_help()


def test_as_a_process_from_another_folder(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "corpus", "analyze", "--image", str(SPHERES), *OPTIONS, "--output-dir", "out", "--json"],
        cwd=tmp_path, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=_environment(),
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["particle_count"] == 4
    assert [path.name for path in tmp_path.iterdir()] == ["out"]


def _environment():
    import os

    return {**os.environ, "PYTHONPATH": str(ROOT)}
