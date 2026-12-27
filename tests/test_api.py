"""The programmatic API: same numbers as the old command line, and no invented scale."""

import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
from agent_helpers import DEMO, IMAGES, ROOT, SPHERES, SPHERES_OPTIONS, FakeYOLO

import corpus.api as api
from corpus.errors import (
    CalibrationError,
    CalibrationRequiredError,
    ExportError,
    ImageReadError,
    LimitExceededError,
    ModelError,
    ParameterError,
    ValidationInputError,
)
from corpus.io.images import ImageLimits
from scripts.build_demo_expected import RUN_CONFIG, load_metadata

_FLAGS = {"--shape-preset": "shape_preset", "--mode": "mode", "--watershed": "watershed"}


def _options_from_flags(flags):
    """Translate the options of ``corpus-measure`` used by the demo baseline."""
    given = dict(zip(flags[::2], flags[1::2], strict=True))
    options = {_FLAGS[name]: value for name, value in given.items() if name in _FLAGS}
    if "watershed" in options:
        options["watershed"] = options["watershed"] == "true"
    for part, prefix in (("core", "--au"), ("outer", "--sio2")):
        if f"{prefix}-min-radius" in given:
            options[f"{part}_radius_nm"] = (float(given[f"{prefix}-min-radius"]), float(given[f"{prefix}-max-radius"]))
    return options


class TestSameResultsAsTheOldCommand:
    @pytest.mark.parametrize("row", load_metadata(), ids=lambda row: row["image_id"])
    def test_demo_images(self, row, tmp_path):
        flags = RUN_CONFIG[row["image_id"]]
        image = DEMO / row["file_path"]
        scale = ["--scale", row["scale_nm"], "--manual-scale-px", row["scale_px"]]
        done = subprocess.run(
            [sys.executable, str(ROOT / "measurement_modes.py"), "--image", str(image), *scale, *flags],
            cwd=tmp_path, capture_output=True, text=True,
        )
        old = json.loads(done.stdout)
        result = api.analyze_image(
            image, scale_nm=float(row["scale_nm"]), scale_px=float(row["scale_px"]), output_dir=tmp_path / "runs",
            **_options_from_flags(flags),
        )
        new = json.loads((result.run.path / "image_001" / "measurements.json").read_text(encoding="utf-8"))

        for key in ("run_fingerprint", "nm_per_px", "summary", "object_summary", "normality_report",
                    "decorated_particle_metrics", "separation_method", "selected_scale", "filter_settings"):
            assert new[key] == old[key], key
        for rows in ("measurements", "class_measurements"):
            assert len(new[rows]) == len(old[rows])
        for new_row, old_row in zip(new["measurements"], old["measurements"], strict=True):
            for key, value in old_row.items():
                if key not in ("inner", "outer"):
                    assert new_row[key] == value
        assert set(old) <= set(new)  # programs that read the old file can read the new one
        old_picture = cv2.imread(str(tmp_path / "processed_image.jpg"))
        new_picture = cv2.imread(str(result.run.path / "image_001" / "processed_image.jpg"))
        assert np.array_equal(old_picture, new_picture)

    def test_two_runs_give_the_same_measurements(self, tmp_path):
        first, second = (api.analyze_image(SPHERES, output_dir=tmp_path, **SPHERES_OPTIONS) for _ in range(2))
        assert first.run_id != second.run_id
        assert first.measurements == second.measurements
        for name in ("image_001/masks/core_labels.png", "image_001/processed_image.jpg"):
            assert (first.run.path / name).read_bytes() == (second.run.path / name).read_bytes()


class TestLibraryBehaviour:
    def test_whole_and_decimal_numbers_are_the_same_analysis(self):
        decimal = {**SPHERES_OPTIONS, "scale_nm": 100.0, "scale_px": 100.0, "core_radius_nm": (5.0, 40.0)}
        prints = [api.analyze_image(SPHERES, **options).records()[0]["run_fingerprint"] for options in (SPHERES_OPTIONS, decimal)]
        assert prints[0] == prints[1]

    def test_prints_nothing_and_leaves_the_working_directory_alone(self, tmp_path, monkeypatch, capfd):
        monkeypatch.chdir(tmp_path)
        api.analyze_image(SPHERES, **SPHERES_OPTIONS)
        assert os.getcwd() == str(tmp_path)
        assert list(tmp_path.iterdir()) == []
        assert capfd.readouterr() == ("", "")

    def test_result_is_json_ready(self, tmp_path):
        result = api.analyze_image(SPHERES, output_dir=tmp_path, **SPHERES_OPTIONS)
        data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        assert data["ok"] is True
        assert data["particle_count"] == data["ready_count"] + data["needs_review_count"] == 4
        for entry in data["artifacts"]:
            assert os.path.getsize(entry["path"]) == entry["bytes"]

    def test_records_hold_no_local_folders(self, tmp_path):
        result = api.analyze_image(SPHERES, output_dir=tmp_path, **SPHERES_OPTIONS)
        for name in ("summary.json", "image_001/measurements.json", "image_001/segmentation.json"):
            assert str(tmp_path) not in (result.run.path / name).read_text(encoding="utf-8")
            assert str(ROOT) not in (result.run.path / name).read_text(encoding="utf-8")

    @pytest.mark.parametrize(("change", "message"), [
        ({"backend": "magic"}, "backend"),
        ({"shape_preset": "cubes"}, "shape_preset"),
        ({"core_radius_nm": (40, 5)}, "smaller"),
        ({"core_radius_nm": (float("nan"), 5)}, "finite"),
        ({"core_radius_nm": 5}, "pair"),
        ({"circularity": (0, 2)}, "at most"),
        ({"ai_confidence": 3}, "at most"),
        ({"gray_range": (0, 100)}, "manual_gray_range"),
        ({"contrast_strategy": "manual_gray_range"}, "gray_range"),
        ({"core_radius_px": (5, 40)}, "pixel_units"),
        ({"exclude_edges": "no"}, "true or false"),
        ({"core_radius": (5, 40)}, "Unknown option"),
    ])
    def test_wrong_options_are_errors(self, change, message):
        with pytest.raises(ParameterError, match=message):
            api.analyze_image(SPHERES, **{**SPHERES_OPTIONS, **change})

    def test_a_failed_analysis_leaves_no_folder(self, tmp_path):
        with pytest.raises(CalibrationRequiredError):
            api.analyze_image(SPHERES, output_dir=tmp_path / "runs")
        assert not (tmp_path / "runs").exists()

    def test_unusable_files(self, tmp_path):
        broken = tmp_path / "broken.png"
        broken.write_bytes(b"not an image")
        text = tmp_path / "notes.txt"
        text.write_text("hello")
        for path in (broken, text, tmp_path / "missing.png"):
            with pytest.raises(ImageReadError):
                api.analyze_image(path, **SPHERES_OPTIONS)

    def test_size_limits_are_checked_before_decoding(self, monkeypatch):
        monkeypatch.setattr("corpus.io.images.read_image", lambda _path: pytest.fail("decoded"))
        with pytest.raises(LimitExceededError, match="pixels"):
            api.analyze_image(SPHERES, limits=ImageLimits(max_pixels=1000), **SPHERES_OPTIONS)
        with pytest.raises(LimitExceededError, match="bytes"):
            api.analyze_image(SPHERES, limits=ImageLimits(max_file_bytes=1000), **SPHERES_OPTIONS)


class TestCalibration:
    def test_no_scale_is_refused_and_says_what_is_missing(self):
        with pytest.raises(CalibrationRequiredError) as caught:
            api.analyze_image(SPHERES)
        error = caught.value.to_dict()
        assert error["code"] == "calibration_required"
        assert error["details"]["scale_bar_candidates"][0]["width_px"] == 100
        assert "Never guess" in error["hint"]

    def test_pixels_without_nanometres_are_refused(self):
        with pytest.raises(CalibrationRequiredError, match="scale_nm"):
            api.analyze_image(SPHERES, scale_px=100)

    def test_detected_bar_is_never_verified(self):
        result = api.analyze_image(SPHERES, scale_nm=100)
        assert result.summary["calibration"]["state"] == "auto_detected"
        assert result.summary["calibration_verified"] is False
        assert any("person must confirm" in row["message"] for row in result.summary["warnings"])

    def test_detected_bar_cannot_be_confirmed(self):
        with pytest.raises(CalibrationError, match="explicit"):
            api.analyze_image(SPHERES, scale_nm=100, calibration_confirmed=True)

    @pytest.mark.parametrize("scale", [
        {"scale_nm": 100, "scale_px": 100}, {"scale_nm": 100, "scale_line": (384, 486, 484, 486)}, {"nm_per_px": 1.0},
    ])
    def test_explicit_scale(self, scale):
        options = {**SPHERES_OPTIONS, "scale_nm": None, "scale_px": None, **scale}
        given = api.analyze_image(SPHERES, **options).summary
        assert given["calibration"]["state"] == "provided"
        assert given["calibration"]["nm_per_px"] == 1.0
        assert given["calibration_verified"] is False
        confirmed = api.analyze_image(SPHERES, calibration_confirmed=True, **options).summary
        assert confirmed["calibration_verified"] is True

    @pytest.mark.parametrize("scale", [
        {"scale_nm": 0, "scale_px": 100}, {"scale_nm": -5, "scale_px": 100}, {"scale_nm": 100, "scale_px": 0},
        {"nm_per_px": 1, "scale_nm": 100}, {"scale_nm": 100, "scale_px": 5, "scale_line": (0, 0, 5, 5)},
        {"scale_nm": 100, "scale_line": (5, 5, 5, 5)}, {"scale_nm": 100, "scale_line": (0, 0, 9000, 0)},
        {"nm_per_px": 1e-9}, {"nm_per_px": 1e9}, {"scale_nm": 100, "scale_px": 1e-9}, {"scale_nm": 1e-9, "scale_px": 100},
        {"scale_nm": 1e-9, "scale_line": (0, 0, 100, 0)},
    ])
    def test_impossible_scales(self, scale):
        with pytest.raises((ParameterError, CalibrationError)):
            api.analyze_image(SPHERES, **scale)

    def test_a_scale_that_contradicts_the_image_is_flagged(self):
        summary = api.analyze_image(SPHERES, scale_nm=100, scale_px=250).summary
        assert any("differs from the bars" in row["message"] for row in summary["warnings"])

    def test_image_without_a_bar(self, tmp_path, blank_image):
        path = tmp_path / "blank.png"
        cv2.imwrite(str(path), blank_image)
        with pytest.raises(CalibrationError, match="scale bar"):
            api.analyze_image(path, scale_nm=100)
        assert api.detect_scale_bar(path)["candidates"] == []


class TestPixelUnits:
    IMAGE = IMAGES / "demo_006_mixed_sizes.png"  # 1.5 nm per pixel

    def test_pixels_are_the_calibrated_result_divided_by_the_scale(self):
        common = {"shape_preset": "spheres", "mode": "both"}
        in_nm = api.analyze_image(self.IMAGE, scale_nm=150, scale_px=100, core_radius_nm=(9, 60),
                                  outer_radius_nm=(30, 135), **common)
        in_px = api.analyze_image(self.IMAGE, pixel_units=True, core_radius_px=(6, 40), outer_radius_px=(20, 90), **common)
        assert len(in_px.measurements) == len(in_nm.measurements) > 0
        for px, nm in zip(in_px.measurements, in_nm.measurements, strict=True):
            assert px["outer_major_axis"] * 1.5 == pytest.approx(nm["outer_major_axis"])
            assert px["shell_thickness_estimate"] * 1.5 == pytest.approx(nm["shell_thickness_estimate"])

    def test_nothing_is_called_nanometres(self, tmp_path):
        result = api.analyze_image(IMAGES / "demo_005_decorated.png", pixel_units=True, shape_preset="decorated", mode="both",
                                   core_radius_px=(4, 20), outer_radius_px=(40, 110), output_dir=tmp_path)
        record = result.records()[0]
        assert record["units"] == "px"
        assert record["nm_per_px"] is None
        assert record["calibration"]["state"] == "none"
        assert "decoration_density_per_1000_nm2" not in json.dumps(record["measurements"])
        header = (result.run.path / "measurements.csv").read_text(encoding="utf-8").splitlines()[0]
        assert "diameter_px" in header
        assert "_nm," not in header
        assert any("No calibration" in row["message"] for row in result.summary["warnings"])

    def test_limits_in_nanometres_are_refused(self):
        with pytest.raises(ParameterError, match="without a calibration"):
            api.analyze_image(self.IMAGE, pixel_units=True, core_radius_nm=(5, 40))

    def test_default_nanometre_limits_are_not_reused_as_pixels(self):
        with pytest.raises(ParameterError, match="in pixels"):
            api.analyze_image(self.IMAGE, pixel_units=True)

    def test_scale_and_pixel_units_exclude_each_other(self):
        with pytest.raises(ParameterError, match="Choose one"):
            api.analyze_image(self.IMAGE, pixel_units=True, scale_nm=100)


class TestCounting:
    def test_core_and_shell_are_one_particle(self):
        assert api.count_particles(api.analyze_image(SPHERES, **SPHERES_OPTIONS))["particle_count"] == 4

    def test_generic_preset_does_not_count_cores_twice(self):
        result = api.analyze_image(SPHERES, **{**SPHERES_OPTIONS, "shape_preset": "generic"})
        assert len(result.measurements) == 8  # four cores and four outer contours, never paired
        counted = api.count_particles(result)
        assert counted["particle_count"] == 4
        assert counted["totals"]["nested_cores_not_counted"] == 4

    def test_decorations_are_not_particles(self):
        result = api.analyze_image(IMAGES / "demo_005_decorated.png", scale_nm=100, scale_px=100, shape_preset="decorated",
                                   mode="both", core_radius_nm=(4, 20), outer_radius_nm=(40, 110))
        counted = api.count_particles(result)
        assert counted["particle_count"] == 2
        assert counted["totals"]["decorations_on_carriers"] == 11

    def test_criteria(self):
        result = api.analyze_image(SPHERES, **SPHERES_OPTIONS)
        assert api.count_particles(result, min_diameter=100)["particle_count"] == 3
        assert api.count_particles(result, min_diameter=100, max_diameter=110)["particle_count"] == 2
        assert api.count_particles(result, structure="core_only")["particle_count"] == 0
        assert api.count_particles(result, review="needs_review")["particle_count"] == 0
        with pytest.raises(ParameterError):
            api.count_particles(result, min_diameter=10, max_diameter=5)

    def test_counts_are_preliminary(self):
        result = api.analyze_image(SPHERES, **SPHERES_OPTIONS)
        assert result.summary["count_status"] == "preliminary"
        assert result.summary["provenance"]["human_reviewed"] is False


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    """One stored run, without the formats that the export tests write later."""
    return api.analyze_image(SPHERES, output_dir=tmp_path_factory.mktemp("runs"), formats=["json", "jpg"], **SPHERES_OPTIONS)


def assert_no_local_folders(run_path, *folders):
    import zipfile

    [package] = run_path.glob("*.zip")
    with zipfile.ZipFile(package) as archive:
        for name in archive.namelist():
            for folder in folders:
                # JSON writes a Windows backslash twice.
                for text in (str(folder), json.dumps(str(folder))[1:-1]):
                    assert text.encode() not in archive.read(name), name


class TestExports:
    def test_masks_match_the_measurements(self, result):
        api.export_results(result, ["png"])
        folder = result.run.path / "image_001" / "masks"
        record = json.loads((folder.parent / "measurements.json").read_text(encoding="utf-8"))
        for name, class_name in (("core", "Au_decorations"), ("outer", "SiO2_carrier")):
            labels = cv2.imread(str(folder / f"{name}_labels.png"), cv2.IMREAD_UNCHANGED)
            binary = cv2.imread(str(folder / f"{name}_mask.png"), cv2.IMREAD_UNCHANGED)
            rows = [row for row in record["class_measurements"] if row["class"] == class_name]
            assert labels.dtype == np.uint16
            assert labels.shape == (record["image"]["height"], record["image"]["width"])
            assert set(np.unique(labels)) == {0, *(row["mask_label"] for row in rows)}
            assert set(np.unique(binary)) == {0, 255}
            assert np.array_equal(binary > 0, labels > 0)
            for row in rows:
                # The area of a contour leaves out half of its border pixels.
                assert (labels == row["mask_label"]).sum() == pytest.approx(row["area_px"], rel=0.08)
                assert labels[round(row["center_y"]), round(row["center_x"])] == row["mask_label"]

    def test_masks_are_never_jpeg(self, result):
        api.export_results(result, ["png"])
        assert {entry["mime_type"] for entry in result.run.artifacts() if entry["kind"] == "mask"} == {"image/png"}

    def test_coco_agrees_with_the_counts(self, result):
        api.export_results(result, ["coco"])
        coco = json.loads((result.run.path / "annotations_coco.json").read_text(encoding="utf-8"))
        per_class = [sum(1 for row in coco["annotations"] if row["category_id"] == index) for index in (0, 1)]
        assert per_class == [4, 4]
        assert [category["name"] for category in coco["categories"]] == ["Au_core", "SiO2_outer"]
        for row in coco["annotations"]:
            points = np.array(row["segmentation"][0], dtype=np.int32).reshape(-1, 2)
            assert list(cv2.boundingRect(points)) == row["bbox"]
            assert row["image_id"] == coco["images"][0]["id"]
        assert "not reviewed" in coco["info"]["description"]

    def test_tables_and_figure(self, result):
        written = {entry["name"] for entry in api.export_results(result, ["csv", "figures"])["artifacts"]}
        assert written == {"measurements.csv", "statistics.csv", "figures/size_distribution.png"}
        lines = (result.run.path / "measurements.csv").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 + 4
        assert cv2.imread(str(result.run.path / "figures" / "size_distribution.png")) is not None

    def test_package_is_complete_and_has_no_local_folders(self, result):
        import zipfile

        api.export_results(result, ["csv", "png", "zip"])
        [package] = result.run.path.glob("*.zip")
        with zipfile.ZipFile(package) as archive:
            assert archive.testzip() is None
            names = {name.split("/", 1)[1] for name in archive.namelist()}
            assert {"manifest.json", "summary.json", "measurements.csv", "image_001/processed_image.jpg",
                    "image_001/masks/core_labels.png"} <= names
            for name in archive.namelist():
                if name.endswith(".json"):
                    assert str(ROOT) not in archive.read(name).decode("utf-8")

    def test_annotated_image_cannot_be_rebuilt(self, tmp_path):
        result = api.analyze_image(SPHERES, output_dir=tmp_path, formats=["json"], **SPHERES_OPTIONS)
        with pytest.raises(ExportError, match="original image"):
            api.export_results(result, ["jpg"])

    def test_results_in_memory_cannot_be_exported(self):
        with pytest.raises(ParameterError, match="only in memory"):
            api.export_results(api.analyze_image(SPHERES, **SPHERES_OPTIONS), ["csv"])

    def test_file_names_cannot_inject_formulas(self, tmp_path):
        image = tmp_path / "=1+1.png"
        image.write_bytes(SPHERES.read_bytes())
        result = api.analyze_image(image, output_dir=tmp_path / "runs", sample_id="@cmd", **SPHERES_OPTIONS)
        table = (result.run.path / "measurements.csv").read_text(encoding="utf-8")
        assert "'=1+1.png,'@cmd" in table


class TestStatistics:
    def test_match_the_documented_values(self):
        pooled = api.get_statistics(api.analyze_image(SPHERES, **SPHERES_OPTIONS))["pooled"]
        assert pooled["core_diameter"]["mean"] == pytest.approx(39.5)
        assert pooled["outer_diameter"]["mean"] == pytest.approx(105.0)
        assert pooled["shell_thickness"]["mean"] == pytest.approx(32.75)
        assert pooled["outer_diameter"]["sd"] == pytest.approx(np.std([124, 106, 90, 100], ddof=1))

    def test_missing_sizes_are_not_zeros(self):
        result = api.analyze_image(IMAGES / "demo_003_touching_spheres.png", scale_nm=50, scale_px=100, core_radius_nm=(10, 40))
        pooled = api.get_statistics(result)["pooled"]
        assert "outer_diameter" not in pooled
        assert "shell_thickness" not in pooled


class TestModels:
    @pytest.fixture
    def weights(self, tmp_path, monkeypatch):
        """A file that passes for weights, loaded as a :class:`FakeYOLO`."""
        path = tmp_path / "custom.pt"
        path.write_bytes(b"weights")
        fake, loads = FakeYOLO(), []

        def load(self):
            if self._model is None:
                loads.append(self.model_path)
                self._model = fake
            return self._model

        monkeypatch.setattr("corpus.segmentation.backends.YOLOSegBackend._load_model", load)
        monkeypatch.setattr(api, "_model_cache", {})
        fake.loads = loads
        return path, fake

    def test_proposals_always_need_review(self, weights):
        path, _ = weights
        result = api.analyze_image(SPHERES, backend="ai", model=str(path), scale_nm=100, scale_px=100, mode="both")
        assert result.summary["particle_count"] == 1
        assert result.summary["ready_count"] == 0
        assert any("human review" in row["message"] for row in result.summary["warnings"])
        assert any("not one of the registered" in row["message"] for row in result.summary["warnings"])

    def test_provenance_identifies_the_model_and_the_inference(self, weights):
        path, _ = weights
        from corpus.io import file_sha256

        record = api.analyze_image(SPHERES, backend="ai", model=str(path), scale_nm=100, scale_px=100, mode="both",
                                   ai_confidence=0.4).records()[0]
        provenance = record["provenance"]
        assert provenance["model"]["sha256"] == file_sha256(path)
        assert provenance["backend_requested"] == provenance["backend_used"] == "ai"
        assert provenance["inference"]["confidence_threshold"] == 0.4
        assert provenance["inference"]["image_size_requested"] == 1024
        assert provenance["inference"]["device_used"] == "cpu"
        assert provenance["deterministic"] is False
        assert record["run_fingerprint"]["settings_schema"] == 2
        assert str(path.parent) not in json.dumps(record)

    def test_fallback_is_recorded(self, weights):
        path, fake = weights
        fake.empty = True
        result = api.analyze_image(SPHERES, backend="hybrid", model=str(path), **SPHERES_OPTIONS)
        provenance = result.records()[0]["provenance"]
        assert provenance["backend_requested"] == "hybrid"
        assert provenance["backend_used"] == "classical"
        assert provenance["fallback"]["used"] is True
        assert provenance["fallback"]["reason"]
        assert result.summary["ready_count"] == 0

    def test_the_network_is_loaded_once(self, weights, tmp_path):
        path, fake = weights
        api.analyze_batch(sorted(IMAGES.glob("*.png"))[:3], output_dir=tmp_path / "runs", backend="ai", model=str(path),
                          pixel_units=True, auto_image_size=False)
        assert fake.calls == 3
        assert len(fake.loads) == 1
        api.analyze_image(SPHERES, backend="ai", model=str(path), pixel_units=True, ai_confidence=0.9)
        assert len(fake.loads) == 1
        path.write_bytes(b"other weights")
        api.analyze_image(SPHERES, backend="ai", model=str(path), pixel_units=True)
        assert len(fake.loads) == 2

    def test_the_package_does_not_say_where_the_model_was(self, weights, tmp_path):
        path, _ = weights
        result = api.analyze_image(SPHERES, backend="ai", model=str(path), pixel_units=True, output_dir=tmp_path / "runs",
                                   formats=["zip"])
        assert_no_local_folders(result.run.path, tmp_path, ROOT)

    def test_missing_weights(self, tmp_path):
        with pytest.raises(ModelError, match="not found"):
            api.analyze_image(SPHERES, backend="ai", model=str(tmp_path / "none.pt"), pixel_units=True)


def test_inspection_describes_without_measuring(tmp_path):
    data = api.inspect_image(SPHERES)
    assert (data["width"], data["height"], data["format"]) == (512, 512, "PNG")
    assert data["scale_bar_candidates"] == 1
    deep = tmp_path / "deep.tif"
    cv2.imwrite(str(deep), np.full((300, 300), 4000, dtype=np.uint16))
    assert any("8-bit" in text for text in api.inspect_image(deep)["warnings"])


def test_scale_detection_never_gives_nanometres():
    data = api.detect_scale_bar(SPHERES)
    assert data["candidates"][0]["width_px"] == 100
    assert data["verified"] is False
    assert data["scale_nm"] is None


def test_validation_against_the_ground_truth(tmp_path):
    truth = json.loads((DEMO / "ground_truth.json").read_text(encoding="utf-8"))["demo_001_core_shell_spheres"]
    rows = ["image_id,particle_id,center_x,center_y,reference_core_nm,reference_outer_nm,reference_shell_nm"]
    for particle in truth["particles"]:
        x, y = particle["center"]
        rows.append(f"{SPHERES.name},{particle['particle_id']},{x},{y},{particle['core_diameter_nm']},"
                    f"{particle['outer_diameter_nm']},{particle['shell_thickness_nm']}")
    rows.append(f"{SPHERES.name},absent,450,60,40,100,30")
    reference = tmp_path / "reference.csv"
    reference.write_text("\n".join(rows), encoding="utf-8")
    result = api.analyze_image(SPHERES, output_dir=tmp_path / "runs", **SPHERES_OPTIONS)
    report = api.validate_measurements(result, reference, figures=False)
    counts = report["quantities"]["outer_nm"]["counts"]
    assert counts["reference_particles"] == 5
    assert counts["matched_particles"] == 4
    assert counts["missed_by_corpus"] == 1
    assert report["quantities"]["outer_nm"]["metrics"]["mae"] < 3
    assert (result.run.path / "validation" / "report.md").is_file()


class TestValidationNames:
    """Two microscopes, or two sessions, often give the same name to different images."""

    @pytest.fixture
    def run(self, tmp_path):
        for folder, source in (("monday", SPHERES), ("tuesday", IMAGES / "demo_006_mixed_sizes.png")):
            (tmp_path / folder).mkdir()
            shutil.copy(source, tmp_path / folder / "sample.png")
        return api.analyze_batch([tmp_path / "monday" / "sample.png", tmp_path / "tuesday" / "sample.png"],
                                 output_dir=tmp_path / "runs", **SPHERES_OPTIONS)

    @staticmethod
    def reference(folder, image, record):
        rows = [f"{image},{row['center_x']},{row['center_y']},{row['outer_major_axis']}"
                for row in record["measurements"] if row["outer"]]
        path = folder / "reference.csv"
        path.write_text("\n".join(["image_id,center_x,center_y,reference_outer_nm", *rows]), encoding="utf-8")
        return path, len(rows)

    @pytest.mark.parametrize("name", ["sample.png", "sample"])
    def test_a_repeated_name_is_refused(self, name, run, tmp_path):
        path, _ = self.reference(tmp_path, name, run.records()[1])
        with pytest.raises(ValidationInputError, match="image_001, image_002"):
            api.validate_measurements(run, path, figures=False)
        assert not (run.run.path / "validation").exists()

    def test_an_image_without_results_also_counts(self, tmp_path):
        for folder, data in (("monday", SPHERES.read_bytes()), ("tuesday", b"damaged")):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "sample.png").write_bytes(data)
        run = api.analyze_batch([tmp_path / "monday" / "sample.png", tmp_path / "tuesday" / "sample.png"],
                                output_dir=tmp_path / "runs", **SPHERES_OPTIONS)
        path, _ = self.reference(tmp_path, "sample.png", run.records()[0])
        with pytest.raises(ValidationInputError, match="more than one"):
            api.validate_measurements(run, path, figures=False)

    def test_one_image_cannot_have_two_names(self, tmp_path):
        path = tmp_path / "reference.csv"
        path.write_text("image_id,center_x,center_y,reference_outer_nm\nonly.png,1,1,5\nimage_001,9,9,5\n", encoding="utf-8")
        shutil.copy(SPHERES, tmp_path / "only.png")
        single = api.analyze_image(tmp_path / "only.png", output_dir=tmp_path / "runs", **SPHERES_OPTIONS)
        with pytest.raises(ValidationInputError, match="two names"):
            api.validate_measurements(single, path, figures=False)

    def test_the_id_of_the_image_tells_them_apart(self, run, tmp_path):
        path, expected = self.reference(tmp_path, "image_002", run.records()[1])
        counts = api.validate_measurements(run, path, figures=False)["quantities"]["outer_nm"]["counts"]
        assert counts["reference_particles"] == counts["matched_particles"] == expected
        assert counts["extra_in_corpus"] == 0

    def test_the_exact_file_name_wins_over_an_id(self, tmp_path):
        # A file may be called like the id of another image.
        shutil.copy(SPHERES, tmp_path / "image_002.png")
        shutil.copy(IMAGES / "demo_006_mixed_sizes.png", tmp_path / "other.png")
        run = api.analyze_batch([tmp_path / "image_002.png", tmp_path / "other.png"], output_dir=tmp_path / "runs",
                                **SPHERES_OPTIONS)
        path, expected = self.reference(tmp_path, "image_002.png", run.records()[0])
        counts = api.validate_measurements(run, path, figures=False)["quantities"]["outer_nm"]["counts"]
        assert counts["matched_particles"] == expected
        path, _ = self.reference(tmp_path, "image_002", run.records()[0])
        with pytest.raises(ValidationInputError, match="more than one"):
            api.validate_measurements(run, path, figures=False)

    def test_a_table_in_another_encoding_is_explained(self, run, tmp_path):
        path = tmp_path / "latin.csv"
        path.write_bytes("image_id,center_x,center_y,reference_outer_nm\nmu\u00f1oz.png,1,1,5\n".encode("latin-1"))
        with pytest.raises(ValidationInputError, match="UTF-8"):
            api.validate_measurements(run, path, figures=False)


def test_core_imports_no_ai_or_mcp_packages():
    code = "import sys, corpus.api, corpus.cli, corpus.batch, corpus.mcp.service, corpus.mcp.server;" \
           "bad = {'torch', 'ultralytics', 'mcp', 'pydantic', 'anthropic', 'openai'} & set(sys.modules); assert not bad, bad"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
