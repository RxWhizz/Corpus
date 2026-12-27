"""Several images in one run, each with its own calibration if needed."""

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

from corpus.errors import AnalysisCancelledError, LimitExceededError, ParameterError
from corpus.io.images import IMAGE_EXTENSIONS
from corpus.io.provenance import file_sha256
from corpus.runs import RunWriter, normalize_formats

__all__ = ["MANIFEST_COLUMNS", "MAX_IMAGES", "BatchItem", "analyze_batch", "collect_items", "read_manifest"]

log = logging.getLogger("corpus")

#: Default cap on the images of one run.
MAX_IMAGES = 1000


def _numbers(text):
    return [float(part) for part in text.replace(";", " ").replace(",", " ").split()]


def _flag(text):
    lowered = text.lower()
    if lowered in ("true", "yes", "1"):
        return True
    if lowered in ("false", "no", "0"):
        return False
    raise ValueError(text)


#: Columns of a manifest besides the image and ``sample_id``, and how their text is read.
#: Pairs and lines are written as ``5;40`` or ``384;486;484;486``.
MANIFEST_COLUMNS = {
    "scale_nm": float,
    "scale_px": float,
    "scale_line": lambda text: tuple(_numbers(text)),
    "nm_per_px": float,
    "calibration_confirmed": _flag,
    "shape_preset": str,
    "mode": str,
    "core_radius_nm": lambda text: tuple(_numbers(text)),
    "outer_radius_nm": lambda text: tuple(_numbers(text)),
    "core_radius_px": lambda text: tuple(_numbers(text)),
    "outer_radius_px": lambda text: tuple(_numbers(text)),
    "watershed": lambda text: text if text == "auto" else _flag(text),
}


@dataclass(frozen=True)
class BatchItem:
    """One image of a batch, with the options that differ from the ones of the run."""

    path: Path
    sample_id: str | None = None
    changes: dict = field(default_factory=dict)


def read_manifest(path, base_dir=None):
    """Read a calibration table. Relative image paths start at ``base_dir`` or at the table's folder."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ParameterError(f"Manifest not found: {path}")
    base = Path(base_dir).expanduser() if base_dir else path.parent
    items = []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = [name.strip() for name in reader.fieldnames or []]
            reader.fieldnames = columns
            if "image" not in columns:
                raise ParameterError(f"{path.name} needs a column named image.", details={"columns": columns})
            unknown = sorted(set(columns) - set(MANIFEST_COLUMNS) - {"image", "sample_id", "notes"})
            if unknown:
                raise ParameterError(
                    f"{path.name} has columns Corpus does not know: {', '.join(unknown)}.",
                    hint=f"Valid columns: image, sample_id, notes, {', '.join(MANIFEST_COLUMNS)}.",
                )
            for line, row in enumerate(reader, start=2):
                name = (row["image"] or "").strip()
                if not name:
                    raise ParameterError(f"{path.name}, line {line}: the image is missing.")
                changes = {}
                for column, convert in MANIFEST_COLUMNS.items():
                    text = (row.get(column) or "").strip()
                    if not text:
                        continue
                    try:
                        changes[column] = convert(text)
                    except ValueError:
                        raise ParameterError(f"{path.name}, line {line}: {column} has an invalid value: {text!r}.") from None
                items.append(BatchItem(base / Path(name), (row.get("sample_id") or "").strip() or None, changes))
    except UnicodeDecodeError as error:
        raise ParameterError(f"{path.name} is not UTF-8 text.") from error
    if not items:
        raise ParameterError(f"{path.name} lists no images.")
    return items


def collect_items(images=None, input_dir=None, manifest=None):
    """Images from a list, a folder (not its subfolders) and/or a manifest, in a stable order.

    With a folder and a manifest, the manifest gives the calibration and the folder adds
    the images that the manifest does not mention.
    """
    items = [image if isinstance(image, BatchItem) else BatchItem(Path(image).expanduser()) for image in images or ()]
    if manifest:
        items += read_manifest(manifest, input_dir)
    if input_dir:
        folder = Path(input_dir).expanduser()
        if not folder.is_dir():
            raise ParameterError(f"Input folder not found: {folder}")
        known = {item.path.resolve() for item in items}
        items += [
            BatchItem(path)
            for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS and path.resolve() not in known
        ]
    if not items:
        raise ParameterError("There are no images to analyse.", hint=f"Accepted types: {', '.join(IMAGE_EXTENSIONS)}.")
    return items


def analyze_batch(images=None, *, input_dir=None, manifest=None, output_dir, formats=None, options=None,
                  limits=None, max_images=MAX_IMAGES, on_progress=None, should_cancel=None,
                  allow_custom_model=True, **changes):
    """Measure several images into one new run folder.

    A problem with one image is recorded and the rest continue. The exceptions are
    problems of the run itself, such as invalid options or a missing model.

    ``on_progress(done, total, file_name)`` is called before each image and at the end.
    ``should_cancel()`` is asked before each image; the finished ones are kept.
    """
    from corpus.api import AnalysisResult, _analyze_one, _options, error_record
    from corpus.models import resolve_model

    options = _options(options, changes)
    formats = normalize_formats(formats)
    items = collect_items(images, input_dir, manifest)
    if len(items) > max_images:
        raise LimitExceededError(f"The batch has {len(items)} images; the limit is {max_images}.")
    if options.uses_model:
        resolve_model(options.model, backend=options.backend, allow_custom=allow_custom_model)

    writer = RunWriter(output_dir, kind="batch", options=options, formats=formats)
    seen = {}
    cancelled = False
    total = len(items)
    try:
        for index, item in enumerate(items, start=1):
            if should_cancel and should_cancel():
                raise AnalysisCancelledError("The batch was cancelled.")
            if on_progress:
                on_progress(index - 1, total, item.path.name)
            image_id = f"image_{index:03d}"
            source = item.path.resolve()
            try:
                digest = file_sha256(source) if source.is_file() else None
                if digest in seen:
                    # The same picture twice would count its particles twice.
                    writer.add_skipped(image_id, source, item.sample_id, "duplicate", sha256=digest, duplicate_of=seen[digest])
                    continue
                item_options = options.updated(**item.changes) if item.changes else options
                analysis = _analyze_one(source, item_options, image_id=image_id, sample_id=item.sample_id, limits=limits,
                                        allow_custom_model=allow_custom_model)
                writer.add(source, analysis)
                seen[digest] = image_id
            except Exception as error:  # one bad image must not lose the others
                record = error_record(error)
                log.warning("%s: %s", item.path.name, record["message"])
                writer.add_failure(image_id, source, item.sample_id, record)
    except (KeyboardInterrupt, AnalysisCancelledError):
        cancelled = True
        done = len(writer.manifest["images"])
        for index, item in enumerate(items[done:], start=done + 1):
            writer.add_skipped(f"image_{index:03d}", item.path.resolve(), item.sample_id, "cancelled")
    skipped = sum(1 for image in writer.manifest["images"] if image["status"] == "skipped_duplicate")
    notes = [f"{skipped} image(s) were skipped because their content is identical to another one."] if skipped else []
    run = writer.finish(cancelled=cancelled, extra_warnings=notes)
    if on_progress and not cancelled:
        on_progress(total, total, "")
    return AnalysisResult(run.summary, writer.records, run)
