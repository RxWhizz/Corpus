"""Pair the detections of a run with reference particles by their position.

Reference tables made by hand or with ImageJ know nothing about the object ids of
Corpus, so particles are paired by their centres. Nothing is dropped: particles that
Corpus missed and detections without a reference stay in the table, and lower the
recall or the precision.
"""

import csv
import math
from pathlib import Path

from corpus.errors import ValidationInputError
from corpus.validation.table import QUANTITIES, _to_float

__all__ = ["MATCH_RADIUS_FRACTION", "load_reference", "match_particles", "match_run"]

#: A detection belongs to a reference particle when their centres are closer than this
#: fraction of the reference radius. Same rule as the synthetic self-check.
MATCH_RADIUS_FRACTION = 0.75

_MEASURED = {
    "diameter_nm": lambda row: row["outer_major_axis"] or row["inner_major_axis"],
    "core_nm": lambda row: row["inner_major_axis"],
    "outer_nm": lambda row: row["outer_major_axis"],
    "shell_nm": lambda row: row["shell_thickness_estimate"],
}


def load_reference(path):
    """Read a reference table into ``{image: [particle, ...]}``."""
    path = Path(path)
    if not path.is_file():
        raise ValidationInputError(f"Reference table not found: {path}")
    try:
        return _read_reference(path)
    except UnicodeDecodeError as error:
        raise ValidationInputError(f"{path.name} is not UTF-8 text.", hint="Save it again as CSV UTF-8.") from error


def _read_reference(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = [name for name in ("image_id", "center_x", "center_y") if name not in columns]
        sizes = [(name, column) for name, column, _ in QUANTITIES if column in columns]
        if missing or not sizes:
            raise ValidationInputError(
                "The reference table needs image_id, center_x and center_y (pixels), and at least one of: "
                + ", ".join(column for _, column, _ in QUANTITIES)
            )
        particles = {}
        for index, raw in enumerate(reader, start=1):
            x, y = _to_float(raw["center_x"]), _to_float(raw["center_y"])
            values = {name: _to_float(raw[column]) for name, column in sizes}
            image = (raw["image_id"] or "").strip()
            if not image or x is None or y is None or not any(values.values()):
                raise ValidationInputError(f"{path.name}, row {index + 1}: image, centre or sizes are missing.")
            particles.setdefault(image, []).append({
                "particle_id": (raw.get("particle_id") or f"ref_{index:04d}").strip(),
                "x": x, "y": y, "values": values,
                "morphology": (raw.get("morphology") or "").strip(),
                "status": (raw.get("status") or "").strip(),
            })
    if not particles:
        raise ValidationInputError(f"The reference table has no rows: {path}")
    return particles


def match_particles(references, detections, nm_per_px):
    """``{reference index: detection index}``, closest pairs first, each one used once."""
    pairs = []
    for i, reference in enumerate(references):
        radius_px = max(value for value in reference["values"].values() if value) / 2 / nm_per_px
        for j, detection in enumerate(detections):
            distance = math.hypot(detection["center_x"] - reference["x"], detection["center_y"] - reference["y"])
            if distance <= radius_px * MATCH_RADIUS_FRACTION:
                pairs.append((distance, i, j))
    matched, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    return matched


def _find_image(name, images):
    """Id of the image a reference table calls ``name``, or ``None``. A name that fits several is an error.

    The complete file name goes first. Then the name without extension and the id in the run.
    """
    found = [image["id"] for image in images if image["file_name"] == name] or [
        image["id"] for image in images if name in (Path(image["file_name"]).stem, image["id"])
    ]
    if len(found) > 1:
        # Choosing one would compare the particles of one image with the ones of another.
        raise ValidationInputError(
            f"{name} is the name of more than one image of this run: {', '.join(found)}.",
            hint="Write the id in image_id if the file names are the same, or the complete file name if they are not. "
                 "manifest.json says which file each id is.",
        )
    return found[0] if found else None


def match_run(references, records, unmeasured=()):
    """``(rows, quantities, notes)`` ready for :func:`corpus.validation.report.build_report`.

    ``unmeasured`` are the manifest entries of the images without results. They count when
    looking for a name, so their particles are never compared with another image.
    """
    measured = {record["image"]["id"]: record for record in records}
    images = [*(record["image"] for record in records), *unmeasured]
    rows, notes, compared = [], [], set()
    quantities = [
        name for name, _, _ in QUANTITIES
        if any(particle["values"].get(name) for particles in references.values() for particle in particles)
    ]
    for image, particles in references.items():
        record = measured.get(_find_image(image, images))
        if record is None:
            notes.append(f"{image} is in the reference table but has no results in this run; it was not compared.")
            continue
        if record["image"]["id"] in compared:
            raise ValidationInputError(f"The reference table gives two names to {record['image']['id']}. Use only one.")
        compared.add(record["image"]["id"])
        detections = [row for row in record["measurements"] if row["count_role"] == "particle"]
        matched = match_particles(particles, detections, record["nm_per_px"])
        mode = f"{record['shape_preset']}/{record['mode']}"
        for index, particle in enumerate(particles):
            detection = detections[matched[index]] if index in matched else None
            row = {"image_id": image, "particle_id": particle["particle_id"], "morphology": particle["morphology"],
                   "mode": mode, "source": image, "status": particle["status"],
                   "notes": "" if detection else "no detection within the match radius"}
            for name in quantities:
                reference = particle["values"].get(name) or None
                row[f"reference_{name}"] = reference
                # A size the reference does not state is not applicable, rather than an error of Corpus.
                row[f"corpus_{name}"] = (_MEASURED[name](detection) or None) if detection and reference else None
            rows.append(row)
        for index, detection in enumerate(detections):
            if index in matched.values():
                continue
            row = {"image_id": image, "particle_id": f"extra_{detection['object_id']}", "morphology": "",
                   "mode": mode, "source": image, "status": "unmatched_detection",
                   "notes": "detected by Corpus with no reference particle"}
            row.update({f"reference_{name}": None for name in quantities})
            row.update({f"corpus_{name}": None for name in quantities})
            overall = next((name for name in ("diameter_nm", "outer_nm", "core_nm") if name in quantities), None)
            if overall:
                row[f"corpus_{overall}"] = _MEASURED[overall](detection) or None
            rows.append(row)
    if not compared:
        raise ValidationInputError("No image of the reference table is in this run. image_id must be the file name.")
    left = [record["image"]["file_name"] for record in records if record["image"]["id"] not in compared]
    if left:
        notes.append(f"{len(left)} image(s) of the run have no reference and were not compared.")
    return rows, quantities, notes
