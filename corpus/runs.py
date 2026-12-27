"""One folder per run, so results are never overwritten and runs can overlap in time.

::

    <output_dir>/run_<id>/
        manifest.json            inputs, options, status of each image, files and versions
        summary.json             counts, pooled statistics and warnings
        measurements.csv         one row per object, every image together
        statistics.csv           descriptive statistics by run, image and sample
        image_001/
            measurements.json    full record; includes every key of corpus-measure
            segmentation.json    measured contours, COCO format
            processed_image.jpg  image with the segmentation drawn on it
            masks/               PNG masks
"""

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from corpus import __version__
from corpus.errors import ExportError, ParameterError, RunError
from corpus.io import artifacts as files
from corpus.io.provenance import environment_info, file_sha256
from corpus.metrology.aggregate import aggregate_statistics, quantity_values
from corpus.metrology.counting import count_objects
from corpus.schemas import RUN_SCHEMA

__all__ = ["DEFAULT_FORMATS", "FORMATS", "Run", "RunWriter", "load_run", "normalize_formats", "summarize_records"]

FORMATS = {
    "json": "Full records and metadata (always written)",
    "csv": "Measurements and statistics tables",
    "jpg": "Images with the segmentation drawn on them",
    "png": "Lossless segmentation masks",
    "coco": "One COCO annotations file for the whole run",
    "figures": "Size distribution histograms",
    "zip": "Everything in one package, without local folder names",
}
DEFAULT_FORMATS = ("json", "csv", "jpg", "png")
_RUN_ID = re.compile(r"\d{8}T\d{6}Z_[0-9a-f]{8}")
_KINDS = {
    "manifest.json": "manifest",
    "summary.json": "summary",
    "measurements.csv": "measurements_table",
    "statistics.csv": "statistics_table",
    "measurements.json": "measurements",
    "segmentation.json": "coco_segmentation",
    "annotations_coco.json": "coco_segmentation",
    "processed_image.jpg": "annotated_image",
}
_MIME = {
    ".json": "application/json", ".csv": "text/csv", ".jpg": "image/jpeg", ".png": "image/png",
    ".zip": "application/zip", ".md": "text/markdown",
}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_formats(formats):
    """A tuple of known formats, always with ``json``. Accepts ``"csv,jpg"`` or a list."""
    if formats is None:
        return DEFAULT_FORMATS
    names = formats.split(",") if isinstance(formats, str) else list(formats)
    names = [str(name).strip().lower() for name in names if str(name).strip()]
    aliases = {"jpeg": "jpg", "masks": "png"}
    names = [aliases.get(name, name) for name in names]
    unknown = sorted(set(names) - set(FORMATS))
    if unknown:
        raise ParameterError(f"Unknown format: {', '.join(unknown)}.", hint=f"Valid formats: {', '.join(FORMATS)}.")
    return tuple(name for name in FORMATS if name == "json" or name in names)


def _grouped_warnings(records, extra=()):
    """Each distinct warning once, with the images it refers to."""
    grouped = {}
    for record in records:
        for message in record["warnings"]:
            grouped.setdefault(message, []).append(record["image"]["id"])
    return [{"message": message, "images": []} for message in extra] + [
        {"message": message, "images": images} for message, images in grouped.items()
    ]


def summarize_records(records, *, run_id=None, status="completed", images=(), extra_warnings=()):
    """The compact answer to an analysis. It is ``summary.json`` and what agents receive."""
    counts = [count_objects(record["measurements"]) for record in records]
    totals = {key: sum(count[key] for count in counts) for key in counts[0]} if counts else {
        "particle_count": 0, "ready_count": 0, "needs_review_count": 0,
    }
    states = {}
    for record in records:
        state = record["calibration"]["state"]
        states[state] = states.get(state, 0) + 1
    statistics = aggregate_statistics(records)
    failed = [image for image in images if image["status"] == "failed"]
    return {
        "ok": status in ("completed", "completed_with_errors"),
        "schema_version": RUN_SCHEMA,
        "run_id": run_id,
        "status": status,
        "corpus_version": __version__,
        "backend": records[0]["provenance"]["backend_requested"] if records else None,
        "units": statistics["units"],
        "particle_count": totals["particle_count"],
        "ready_count": totals["ready_count"],
        "needs_review_count": totals["needs_review_count"],
        "counts": totals,
        "count_status": "preliminary",
        "count_status_meaning": (
            "Automatic detections. 'ready' means that no automatic check failed, not that a person reviewed them."
        ),
        "calibration_verified": bool(records) and set(states) == {"verified"},
        "calibration_states": states,
        "calibration": records[0]["calibration"] if len(records) == 1 else None,
        "images": {
            "total": len(images) or len(records),
            "analysed": len(records),
            "failed": len(failed),
            "skipped": sum(1 for image in images if image["status"].startswith("skipped")),
            "samples": statistics["samples"],
        },
        "statistics": {
            "pooled": statistics["pooled"],
            "between_images": statistics["between_images"],
            "between_samples": statistics["between_samples"],
        },
        "warnings": _grouped_warnings(records, extra_warnings),
        "errors": [
            {"image": image["id"], "file_name": image["file_name"], **image["error"]} for image in failed
        ],
        "provenance": {
            "fingerprints": {record["image"]["id"]: record["run_fingerprint"] for record in records},
            "model": next((record["provenance"]["model"] for record in records if record["provenance"]["model"]), None),
            "fallback_used": any(record["provenance"]["fallback"]["used"] for record in records),
            "human_reviewed": False,
        },
    }


class Run:
    """A stored run, opened for reading and for exporting."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RunError(f"There is no readable run in {self.path}.") from error
        if self.manifest.get("schema_version") != RUN_SCHEMA:
            raise RunError(f"{self.path.name} uses a format this version cannot read.")
        self._records = None

    @property
    def id(self):
        return self.manifest["run_id"]

    @property
    def summary(self):
        try:
            return json.loads((self.path / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RunError(f"Run {self.id} has no summary: it is still running or was interrupted.") from error

    def records(self):
        """Full records of the images analysed without errors, in order."""
        if self._records is None:
            self._records = [
                self._read(image["id"], "measurements.json")
                for image in self.manifest["images"]
                if image["status"] == "completed"
            ]
        return self._records

    def _read(self, image_id, name):
        try:
            return json.loads((self.path / image_id / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RunError(
                f"{image_id}/{name} is missing or damaged in run {self.id}.", hint="Analyse the images again."
            ) from error

    def artifacts(self):
        """Files of the run, with absolute paths."""
        return [{**entry, "path": str(self.path / entry["name"])} for entry in self.manifest["artifacts"]]

    def export(self, formats):
        """Write the missing files for ``formats`` from the stored results. Nothing is measured again."""
        formats = normalize_formats(formats)
        records = self.records()
        if not records:
            raise ExportError(f"Run {self.id} has no analysed images to export.")
        written = []
        if "csv" in formats:
            written.append(files.write_csv(self.path / "measurements.csv", *files.measurement_table(records)))
            table = files.statistics_table(aggregate_statistics(records))
            written.append(files.write_csv(self.path / "statistics.csv", *table))
        if "jpg" in formats:
            for record in records:
                overlay = self.path / record["image"]["id"] / "processed_image.jpg"
                if not overlay.is_file():
                    raise ExportError(
                        "The annotated images were not saved in this run and need the original image.",
                        hint="Run the analysis again with the jpg format.",
                    )
                written.append(overlay)
        if {"png", "coco"} & set(formats):
            documents = [self._read(record["image"]["id"], "segmentation.json") for record in records]
            if "png" in formats:
                for record, document in zip(records, documents, strict=True):
                    written += files.write_masks(self.path / record["image"]["id"] / "masks", document)
            if "coco" in formats:
                written.append(files.write_json(self.path / "annotations_coco.json", files.merge_coco(documents)))
        if "figures" in formats:
            values = {}
            for record in records:
                for name, data in quantity_values(record).items():
                    values.setdefault(name, []).extend(data)
            if values:
                note = f"Corpus {__version__}, automatic detections, {len(records)} image(s)"
                target = self.path / "figures" / "size_distribution.png"
                written.append(files.write_size_figure(target, values, records[0]["units"], note))
        self._refresh_artifacts()
        if "zip" in formats:
            written.append(files.write_zip(self.path / f"{self.path.name}.zip", self.path))
            self._refresh_artifacts()
        names = {path.relative_to(self.path).as_posix() for path in written}
        return [entry for entry in self.artifacts() if entry["name"] in names]

    def _refresh_artifacts(self):
        listed = []
        for path in sorted(self.path.rglob("*")):
            name = path.relative_to(self.path).as_posix()
            if not path.is_file() or path.is_symlink() or path.name == "manifest.json" or path.suffix == ".tmp":
                continue
            kind = _KINDS.get(path.name) or {"masks": "mask", "figures": "figure"}.get(path.parent.name)
            listed.append({
                "name": name,
                "kind": kind or {".zip": "package"}.get(path.suffix, "other"),
                "mime_type": _MIME.get(path.suffix, "application/octet-stream"),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            })
        self.manifest["artifacts"] = listed
        files.write_json(self.path / "manifest.json", self.manifest)


class RunWriter:
    """Creates a run folder and fills it image by image."""

    def __init__(self, output_dir, *, kind, options, formats):
        self.formats = normalize_formats(formats)
        output_dir = Path(output_dir).expanduser().resolve()
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            while True:
                run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{secrets.token_hex(4)}"
                path = output_dir / f"run_{run_id}"
                try:
                    path.mkdir()  # fails if it exists: two runs can never share a folder
                    break
                except FileExistsError:
                    continue
        except OSError as error:
            raise ExportError(
                f"Could not create a folder for the results in {output_dir}: {error.strerror}.",
                hint="Choose a folder where you can write.",
            ) from error
        self.path, self.id = path, run_id
        self.records = []
        self.manifest = {
            "schema_version": RUN_SCHEMA,
            "run_id": run_id,
            "kind": kind,
            "status": "running",
            "corpus_version": __version__,
            "created_utc": _now(),
            "finished_utc": None,
            "options": options.to_dict(),
            "formats": list(self.formats),
            "images": [],
            "artifacts": [],
            "environment": environment_info(include_ai=options.uses_model),
        }
        self._save()

    def _save(self):
        files.write_json(self.path / "manifest.json", self.manifest)

    def _entry(self, image_id, source, sample_id, status, **extra):
        self.manifest["images"].append({
            "id": image_id,
            "file_name": Path(source).name,
            "source_path": str(source),
            "sample_id": sample_id,
            "status": status,
            **extra,
        })
        self._save()

    def add(self, source, analysis):
        """Store one analysed image."""
        record = analysis.record
        record["run_id"] = self.id
        folder = self.path / record["image"]["id"]
        coco = files.coco_annotations(record)
        files.write_json(folder / "segmentation.json", coco)
        if "png" in self.formats:
            files.write_masks(folder / "masks", coco)
        if "jpg" in self.formats:
            files.write_image(folder / "processed_image.jpg", analysis.overlay)
            record["processed_image_path"] = "processed_image.jpg"
        record["measurements_path"] = "measurements.json"
        files.write_json(folder / "measurements.json", record)
        self.records.append(record)
        self._entry(
            record["image"]["id"], source, record["image"]["sample_id"], "completed",
            sha256=record["image"]["sha256"], calibration=record["calibration"], counts=record["counts"],
        )

    def add_failure(self, image_id, source, sample_id, error):
        # The summary is shared, and source_path already says where the file was.
        error = {**error, "message": error["message"].replace(str(source), Path(source).name)}
        self._entry(image_id, source, sample_id, "failed", error=error)

    def add_skipped(self, image_id, source, sample_id, reason, **extra):
        self._entry(image_id, source, sample_id, f"skipped_{reason}", **extra)

    def finish(self, *, cancelled=False, extra_warnings=()):
        """Write the tables, the summary and the final state. Returns the :class:`Run`."""
        failed = any(image["status"] == "failed" for image in self.manifest["images"])
        if cancelled:
            status = "cancelled"
        elif not self.records:
            status = "failed"
        else:
            status = "completed_with_errors" if failed else "completed"
        self.manifest.update(status=status, finished_utc=_now())
        self._save()
        summary = summarize_records(
            self.records, run_id=self.id, status=status, images=self.manifest["images"], extra_warnings=extra_warnings
        )
        files.write_json(self.path / "summary.json", summary)
        run = Run(self.path)
        run._records = self.records
        pending = [name for name in self.formats if name not in ("json", "jpg", "png")]
        if self.records and pending:
            run.export(pending)
        else:
            run._refresh_artifacts()
        return run


def load_run(run, output_dir=None):
    """Open a run given as a :class:`Run`, a folder, or an id inside ``output_dir``."""
    if isinstance(run, Run):
        return run
    text = str(run)
    run_id = text.removeprefix("run_")
    if _RUN_ID.fullmatch(run_id):
        folder = Path(output_dir or ".").expanduser().resolve() / f"run_{run_id}"
        if folder.is_dir():
            return Run(folder)
        raise RunError(f"Run {run_id} does not exist in {folder.parent}.")
    if output_dir is not None:
        raise RunError(f"{text!r} is not a run id.", hint="Ids look like 20260101T120000Z_1a2b3c4d.")
    return Run(Path(text).expanduser().resolve())
