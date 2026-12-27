"""Batches: isolation between runs, recovery from bad images, calibration per image."""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from agent_helpers import IMAGES, SPHERES, SPHERES_OPTIONS

import corpus.api as api
from corpus.batch import collect_items, read_manifest
from corpus.errors import LimitExceededError, ModelError, ParameterError, RunError
from corpus.runs import Run, load_run

MANIFEST = """\
image,sample_id,scale_nm,scale_px,shape_preset,mode,core_radius_nm,outer_radius_nm,calibration_confirmed
demo_001_core_shell_spheres.png,A,100,100,spheres,both,5;40,30;90,true
demo_006_mixed_sizes.png,B,150,100,spheres,both,8;60,30;140,
demo_003_touching_spheres.png,B,50,100,generic,au,10;40,,
"""


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "calibration.csv"
    path.write_text(MANIFEST, encoding="utf-8")
    return path


@pytest.fixture
def images(tmp_path):
    """A folder with a good image, a damaged one and a copy of the good one."""
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / "a_good.png").write_bytes(SPHERES.read_bytes())
    (folder / "b_broken.png").write_bytes(b"\x89PNG broken")
    (folder / "c_copy.png").write_bytes(SPHERES.read_bytes())
    (folder / "d_good.png").write_bytes((IMAGES / "demo_006_mixed_sizes.png").read_bytes())
    (folder / "readme.txt").write_text("ignored")
    return folder


def test_each_image_uses_its_own_calibration(manifest, tmp_path):
    result = api.analyze_batch(manifest=_absolute(manifest), output_dir=tmp_path / "runs")
    records = {record["image"]["file_name"]: record for record in result.records()}
    assert records["demo_001_core_shell_spheres.png"]["nm_per_px"] == 1.0
    assert records["demo_006_mixed_sizes.png"]["nm_per_px"] == 1.5
    assert records["demo_003_touching_spheres.png"]["nm_per_px"] == 0.5
    assert result.summary["calibration_states"] == {"verified": 1, "provided": 2}
    assert result.summary["calibration_verified"] is False
    alone = api.analyze_image(SPHERES, calibration_confirmed=True, **SPHERES_OPTIONS)
    together = records["demo_001_core_shell_spheres.png"]
    assert together["measurements"] == alone.measurements
    assert together["run_fingerprint"] == alone.records()[0]["run_fingerprint"]


def _absolute(manifest):
    """The same manifest with full paths to the demo images."""
    text = manifest.read_text(encoding="utf-8").replace("\ndemo_", f"\n{IMAGES.as_posix()}/demo_")
    manifest.write_text(text, encoding="utf-8")
    return manifest


def test_statistics_tell_images_and_samples_apart(manifest, tmp_path):
    result = api.analyze_batch(manifest=manifest, input_dir=IMAGES, output_dir=tmp_path, formats=["csv"])
    assert result.summary["images"]["failed"] == 3  # in the folder, but without calibration
    statistics = api.get_statistics(result)
    assert (statistics["images"], statistics["samples"]) == (3, 2)
    assert set(statistics["by_sample"]) == {"A", "B"}
    assert statistics["by_sample"]["A"]["diameter"]["n"] == 4
    pooled = statistics["pooled"]["diameter"]
    assert pooled["n"] == sum(block["diameter"]["n"] for block in statistics["by_image"].values())
    assert statistics["between_images"]["diameter"]["n"] == 3
    assert statistics["between_samples"]["diameter"]["n"] == 2


def test_a_bad_image_does_not_lose_the_others(images, tmp_path):
    seen = []
    result = api.analyze_batch(input_dir=images, output_dir=tmp_path / "runs", on_progress=lambda *step: seen.append(step),
                               **SPHERES_OPTIONS)
    assert result.summary["status"] == "completed_with_errors"
    assert result.summary["ok"] is True
    [error] = result.summary["errors"]
    assert (error["file_name"], error["code"]) == ("b_broken.png", "image_unreadable")
    assert [image["status"] for image in result.run.manifest["images"]] == [
        "completed", "failed", "skipped_duplicate", "completed",
    ]
    assert result.run.manifest["images"][2]["duplicate_of"] == "image_001"
    assert seen[0] == (0, 4, "a_good.png")
    assert seen[-1] == (4, 4, "")


def test_an_unexpected_failure_is_contained_and_not_disclosed(images, tmp_path, monkeypatch):
    import corpus.pipeline

    original = corpus.pipeline.build_warnings

    def fails_once(*args):
        monkeypatch.setattr(corpus.pipeline, "build_warnings", original)
        raise ZeroDivisionError("secret detail")

    monkeypatch.setattr(corpus.pipeline, "build_warnings", fails_once)
    result = api.analyze_batch([images / "a_good.png", images / "d_good.png"], output_dir=tmp_path / "runs", **SPHERES_OPTIONS)
    assert result.summary["images"]["analysed"] == 1
    assert result.summary["errors"][0]["code"] == "internal_error"
    assert "secret" not in json.dumps(result.summary)


def test_the_package_does_not_say_where_a_missing_image_was(images, tmp_path):
    result = api.analyze_batch([images / "a_good.png", images / "gone.png", images / "b_broken.png"],
                               output_dir=tmp_path / "runs", formats=["csv", "coco", "zip"], **SPHERES_OPTIONS)
    messages = [error["message"] for error in result.summary["errors"]]
    assert messages[0] == "Image not found: gone.png"
    [package] = result.run.path.glob("*.zip")
    with zipfile.ZipFile(package) as archive:
        for name in archive.namelist():
            for text in (str(tmp_path), json.dumps(str(tmp_path))[1:-1]):
                assert text.encode() not in archive.read(name), name
    # The run itself still says which file it was.
    assert result.run.manifest["images"][1]["source_path"] == str((images / "gone.png").resolve())


def test_batch_without_a_single_result_is_not_ok(images, tmp_path):
    result = api.analyze_batch([images / "b_broken.png"], output_dir=tmp_path / "runs", formats=["csv", "zip"], **SPHERES_OPTIONS)
    assert result.summary["ok"] is False
    assert result.summary["status"] == "failed"


def test_cancelling_keeps_what_is_done(images, tmp_path):
    answers = iter([False, True])
    result = api.analyze_batch([images / "a_good.png", images / "d_good.png"], output_dir=tmp_path / "runs",
                               should_cancel=lambda: next(answers), **SPHERES_OPTIONS)
    assert result.summary["status"] == "cancelled"
    assert result.summary["images"] == {"total": 2, "analysed": 1, "failed": 0, "skipped": 1, "samples": None}
    assert (result.run.path / "measurements.csv").is_file()
    assert load_run(result.run.path).manifest["status"] == "cancelled"


def test_simultaneous_runs_do_not_mix(tmp_path):
    names = ["demo_001_core_shell_spheres.png", "demo_006_mixed_sizes.png"] * 4
    expected = {name: api.analyze_image(IMAGES / name, **SPHERES_OPTIONS).measurements for name in set(names)}
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(
            lambda name: api.analyze_image(IMAGES / name, output_dir=tmp_path, formats=["csv", "jpg", "png", "figures"],
                                           **SPHERES_OPTIONS),
            names,
        ))
    assert len({result.run.path for result in results}) == len(names)
    for name, result in zip(names, results, strict=True):
        assert result.measurements == expected[name]
        assert result.records()[0]["image"]["file_name"] == name
        assert json.loads((result.run.path / "manifest.json").read_text(encoding="utf-8"))["run_id"] == result.run_id
        assert not list(result.run.path.rglob("*.tmp"))


def test_run_folders_are_never_reused(tmp_path, monkeypatch):
    first = api.analyze_image(SPHERES, output_dir=tmp_path, **SPHERES_OPTIONS)
    tokens = iter([first.run_id.split("_")[1], "0badcafe"])

    class FrozenClock:
        @staticmethod
        def now(_zone):
            from datetime import datetime, timezone
            return datetime.strptime(first.run_id.split("_")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)

    monkeypatch.setattr("corpus.runs.datetime", FrozenClock)
    monkeypatch.setattr("corpus.runs.secrets.token_hex", lambda _size: next(tokens, "0badcafe"))
    before = (first.run.path / "manifest.json").read_bytes()
    second = api.analyze_image(SPHERES, output_dir=tmp_path, formats=["json"], **SPHERES_OPTIONS)
    assert second.run_id.endswith("0badcafe")
    assert (first.run.path / "manifest.json").read_bytes() == before


def test_a_stored_run_can_be_read_later(tmp_path):
    result = api.analyze_image(SPHERES, output_dir=tmp_path, **SPHERES_OPTIONS)
    for reference, folder in ((result.run.path, None), (result.run_id, tmp_path), (f"run_{result.run_id}", tmp_path)):
        run = load_run(reference, folder)
        assert isinstance(run, Run)
        assert api.count_particles(run)["particle_count"] == 4
    page = api.get_results(result.run_id, output_dir=tmp_path, offset=1, limit=2)
    assert [row["object_id"] for row in page["measurements"]] == ["obj_0002", "obj_0003"]
    assert page["page"] == {"offset": 1, "returned": 2, "total": 4, "next_offset": 3}


def test_a_damaged_run_is_reported_as_such(tmp_path):
    folder = api.analyze_image(SPHERES, output_dir=tmp_path, **SPHERES_OPTIONS).run.path
    (folder / "image_001" / "segmentation.json").write_text("{", encoding="utf-8")
    with pytest.raises(RunError, match="segmentation.json"):
        api.export_results(folder, ["coco"])
    (folder / "image_001" / "measurements.json").unlink()
    with pytest.raises(RunError, match="measurements.json"):
        api.count_particles(folder)


@pytest.mark.parametrize("reference", ["../run", "20260101T000000Z_00000000", "run_x", "/etc"])
def test_runs_outside_the_folder_are_not_opened(reference, tmp_path):
    with pytest.raises(RunError):
        load_run(reference, tmp_path)


class TestManifest:
    @pytest.mark.parametrize(("text", "message"), [
        ("file,scale_nm\na.png,1\n", "column named image"),
        ("image,scale\na.png,1\n", "does not know: scale"),
        ("image,scale_nm\na.png,abc\n", "line 2: scale_nm"),
        ("image,scale_nm\n,5\n", "line 2: the image is missing"),
        ("image,calibration_confirmed\na.png,maybe\n", "calibration_confirmed"),
        ("image\n", "lists no images"),
    ])
    def test_mistakes_are_explained(self, text, message, tmp_path):
        path = tmp_path / "manifest.csv"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ParameterError, match=message):
            read_manifest(path)

    def test_spreadsheet_exports_are_read(self, tmp_path):
        path = tmp_path / "manifest.csv"
        path.write_text('image,scale_nm,scale_line\r\nx.png,100,"1,2,3,4"\r\n', encoding="utf-8-sig", newline="")
        [item] = read_manifest(path)
        assert item.path == tmp_path / "x.png"
        assert item.changes == {"scale_nm": 100.0, "scale_line": (1.0, 2.0, 3.0, 4.0)}

    def test_the_manifest_replaces_the_common_calibration(self):
        options = api.AnalysisOptions(scale_nm=100, scale_px=50, calibration_confirmed=True)
        changed = options.updated(nm_per_px=0.5)
        assert (changed.scale_nm, changed.scale_px, changed.calibration_confirmed) == (None, None, False)


def test_problems_of_the_whole_batch_stop_it(images, tmp_path):
    with pytest.raises(LimitExceededError):
        api.analyze_batch(input_dir=images, output_dir=tmp_path / "runs", max_images=2, **SPHERES_OPTIONS)
    with pytest.raises(ParameterError):
        api.analyze_batch(input_dir=images, output_dir=tmp_path / "runs", formats=["pdf"], **SPHERES_OPTIONS)
    with pytest.raises(ModelError):
        api.analyze_batch(input_dir=images, output_dir=tmp_path / "runs", backend="ai", model="none.pt", pixel_units=True)
    with pytest.raises(ParameterError, match="no images"):
        collect_items()
    assert not (tmp_path / "runs").exists()
