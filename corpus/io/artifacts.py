"""Files produced from an image record: overlays, masks, annotations, tables and figures.

Masks are always PNG. JPEG changes pixel values, so it is only used for the
annotated image that people look at.
"""

import csv
import io
import json
import os
import re
import secrets
import zipfile
from pathlib import Path

import cv2
import numpy as np

from corpus.errors import ExportError

__all__ = [
    "COCO_CATEGORIES", "coco_annotations", "label_mask", "measurement_table", "merge_coco", "statistics_table",
    "write_bytes", "write_csv", "write_image", "write_json", "write_masks", "write_size_figure", "write_zip",
]

#: Same ids as the training tools (corpus_pipeline/export_dataset.py).
COCO_CATEGORIES = (
    {"id": 0, "name": "Au_core", "supercategory": "nanoparticle"},
    {"id": 1, "name": "SiO2_outer", "supercategory": "nanoparticle"},
)
_CATEGORY_IDS = {"Au_decorations": 0, "SiO2_carrier": 1}
_MASK_NAMES = {0: "core", 1: "outer"}


def write_bytes(path, data):
    """Write a file in one step, so a reader or an interrupted run never sees half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def write_json(path, data):
    return write_bytes(path, (json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def write_image(path, image):
    """Encode by the extension of ``path``. Unlike ``cv2.imwrite`` it handles any file name on Windows."""
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise ExportError(f"Could not encode {Path(path).name}.")
    return write_bytes(path, data.tobytes())


def _plain(value):
    """Text from file names or tables, made harmless for spreadsheets that evaluate formulas."""
    text = "" if value is None else str(value)
    return f"'{text}" if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def write_csv(path, rows, columns):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: "" if row.get(key) is None else row.get(key) for key in columns} for row in rows)
    return write_bytes(path, buffer.getvalue().encode("utf-8"))


# --- segmentation -------------------------------------------------------------


def coco_annotations(record):
    """The contours that were measured, as COCO. Needs the rows fresh from the pipeline.

    ``mask_label`` links each annotation with the label masks and with the measurement
    of the same name in ``measurements.json``.
    """
    owner = {}
    for row in record["measurements"]:
        for part in (row.get("inner"), row.get("outer")):
            if part is not None:
                owner[id(part)] = row
    annotations = []
    for row in record["class_measurements"]:
        contour = getattr(row, "contour", None)
        if contour is None or len(contour) < 3:
            continue
        points = np.asarray(contour).reshape(-1, 2)
        x, y, width, height = cv2.boundingRect(np.asarray(contour))
        parent = owner.get(id(row), {})
        annotations.append({
            "id": len(annotations) + 1,
            "image_id": 1,
            "category_id": _CATEGORY_IDS[row["class"]],
            "segmentation": [[int(value) for value in points.ravel()]],
            "area": row["area_px"],
            "bbox": [x, y, width, height],
            "iscrowd": 0,
            "attributes": {
                "mask_label": row["mask_label"],
                "object_id": parent.get("object_id"),
                "review_status": parent.get("review_status"),
                "backend": row["backend"],
            },
        })
    image = record["image"]
    return {
        "info": {
            "description": "Segmentation proposed by Corpus. These are predictions, not reviewed ground truth.",
            "corpus_version": record["corpus_version"],
            "run_id": record.get("run_id"),
        },
        "images": [{
            "id": 1,
            "file_name": image["file_name"],
            "width": image["width"],
            "height": image["height"],
            "sha256": image["sha256"],
            "corpus_image_id": image["id"],
            "nm_per_px": record["nm_per_px"],
        }],
        "annotations": annotations,
        "categories": [dict(category) for category in COCO_CATEGORIES],
    }


def merge_coco(documents):
    """One COCO file from the ones of several images, with new consecutive ids."""
    merged = {"info": {}, "images": [], "annotations": [], "categories": [dict(item) for item in COCO_CATEGORIES]}
    for index, document in enumerate(documents, start=1):
        merged["info"] = document["info"]
        merged["images"].append({**document["images"][0], "id": index})
        for annotation in document["annotations"]:
            merged["annotations"].append(
                {**annotation, "id": len(merged["annotations"]) + 1, "image_id": index}
            )
    return merged


def label_mask(coco, category_id):
    """``uint16`` image where each particle of one class has its ``mask_label`` and 0 is background.

    Where two particles of the same class overlap, the pixel keeps the last one. The
    COCO file keeps both contours complete.
    """
    image = coco["images"][0]
    mask = np.zeros((image["height"], image["width"]), dtype=np.uint16)
    for annotation in coco["annotations"]:
        if annotation["category_id"] != category_id:
            continue
        label = annotation["attributes"]["mask_label"]
        if label > np.iinfo(np.uint16).max:
            raise ExportError("There are more particles than a 16-bit mask can label.")
        points = np.array(annotation["segmentation"][0], dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [points], int(label))
    return mask


def write_masks(folder, coco):
    """``*_labels.png`` (16-bit, one value per particle) and ``*_mask.png`` (0 or 255)."""
    written = []
    present = {annotation["category_id"] for annotation in coco["annotations"]}
    for category_id, name in _MASK_NAMES.items():
        if category_id not in present:
            continue
        labels = label_mask(coco, category_id)
        written.append(write_image(Path(folder) / f"{name}_labels.png", labels))
        written.append(write_image(Path(folder) / f"{name}_mask.png", np.where(labels > 0, 255, 0).astype(np.uint8)))
    return written


# --- tables -------------------------------------------------------------------


def measurement_table(records):
    """``(rows, columns)`` with one row per object. A size that was not measured is empty, not zero."""
    units = records[0]["units"] if records else "nm"
    lengths = {
        f"core_diameter_{units}": "inner_major_axis",
        f"core_minor_{units}": "inner_minor_axis",
        f"outer_diameter_{units}": "outer_major_axis",
        f"outer_minor_{units}": "outer_minor_axis",
        f"shell_thickness_{units}": "shell_thickness_estimate",
        f"equivalent_diameter_{units}": "equivalent_diameter",
        "core_outer_ratio": "inner_outer_ratio",
    }
    rows = []
    for record in records:
        image = record["image"]
        for row in record["measurements"]:
            rows.append({
                "run_id": record.get("run_id"),
                "image_id": image["id"],
                "file_name": _plain(image["file_name"]),
                "sample_id": _plain(image.get("sample_id")),
                "object_id": row["object_id"],
                "count_role": row["count_role"],
                "pair_status": row["pair_status"],
                "review_status": row["review_status"],
                "confidence_score": row["confidence_score"],
                "center_x_px": row["center_x"],
                "center_y_px": row["center_y"],
                f"diameter_{units}": row["outer_major_axis"] or row["inner_major_axis"] or None,
                **{column: row[key] or None for column, key in lengths.items()},
                "decoration_count": row.get("decoration_count"),
                "backend": row["backend"],
                "separation_method": row["separation_method"],
                "calibration_state": record["calibration"]["state"],
                "nm_per_px": record["nm_per_px"],
                "flags": "|".join(row["flags"]),
            })
    columns = [
        "run_id", "image_id", "file_name", "sample_id", "object_id", "count_role", "pair_status", "review_status",
        "confidence_score", "center_x_px", "center_y_px", f"diameter_{units}", *lengths, "decoration_count",
        "backend", "separation_method", "calibration_state", "nm_per_px", "flags",
    ]
    return rows, columns


def statistics_table(statistics):
    """``(rows, columns)`` of the aggregate statistics, one row per group and quantity."""
    rows = []

    def add(scope, group, block):
        for quantity, values in block.items():
            units = "" if quantity == "aspect_ratio" else statistics["units"]
            rows.append({"scope": scope, "group": _plain(group), "quantity": quantity, "units": units, **values})

    add("pooled", "", statistics["pooled"])
    for scope in ("by_image", "by_sample"):
        for group, block in statistics[scope].items():
            add(scope, group, block)
    add("between_images", "", statistics["between_images"])
    add("between_samples", "", statistics["between_samples"])
    columns = ["scope", "group", "quantity", "units", "n", "mean", "sd", "cv_percent", "median", "min", "max",
               "p10", "p25", "p75", "p90"]
    return rows, columns


# --- figures ------------------------------------------------------------------

_SURFACE, _INK, _MUTED, _GRID, _FILL = "#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0"
_PANELS = (
    ("outer_diameter", "Outer diameter"),
    ("core_diameter", "Core diameter"),
    ("shell_thickness", "Shell thickness"),
    ("decoration_diameter", "Decoration diameter"),
)


def write_size_figure(path, values, units, note=""):
    """Histogram of each size, side by side. Uses no global Matplotlib state, so threads are safe."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
    except ImportError as error:
        raise ExportError("Figures need matplotlib.") from error

    panels = [(title, values[key]) for key, title in _PANELS if values.get(key)]
    if not panels:
        raise ExportError("There are no measurements to plot.")
    figure = Figure(figsize=(4.2 * len(panels), 3.6), facecolor=_SURFACE, layout="constrained")
    FigureCanvasAgg(figure)
    for index, (title, data) in enumerate(panels, start=1):
        axis = figure.add_subplot(1, len(panels), index, facecolor=_SURFACE)
        data = np.asarray(data, dtype=float)
        if np.ptp(data) < 1e-9 * max(1.0, abs(float(data[0]))):
            edges = np.array([data[0] - 0.5, data[0] + 0.5])
        else:
            edges = np.histogram_bin_edges(data, bins="auto")
        axis.hist(data, bins=edges, color=_FILL, edgecolor=_SURFACE, linewidth=1.5, zorder=2)
        mean = float(data.mean())
        axis.axvline(mean, color=_INK, linewidth=1.2, linestyle=(0, (4, 3)), zorder=3)
        spread = f", SD {data.std(ddof=1):.3g}" if data.size > 1 else ""
        axis.set_title(title, color=_INK, fontsize=11, loc="left", pad=22)
        axis.text(0, 1.03, f"n = {data.size}, mean {mean:.4g} (dashed){spread} {units}", transform=axis.transAxes,
                  color=_MUTED, fontsize=8.5)
        axis.set_xlabel(f"{title} ({units})", color=_MUTED, fontsize=9)
        axis.set_ylabel("Particles", color=_MUTED, fontsize=9)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", color=_GRID, linewidth=0.8, zorder=0)
        axis.tick_params(colors=_MUTED, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(_GRID)
    if note:
        figure.supxlabel(note, color=_MUTED, fontsize=8)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=200, facecolor=_SURFACE)
    return write_bytes(path, buffer.getvalue())


# --- package ------------------------------------------------------------------


def write_zip(path, folder):
    """Every file of a run except other packages. Local folders are removed from the manifest."""
    folder = Path(folder)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for source in sorted(folder.rglob("*")):
            if not source.is_file() or source.is_symlink() or source.suffix in (".zip", ".tmp"):
                continue
            data = source.read_bytes()
            if source == folder / "manifest.json":
                manifest = json.loads(data)
                for image in manifest["images"]:
                    image.pop("source_path", None)
                if manifest["options"].get("model"):
                    manifest["options"]["model"] = re.split(r"[\\/]", manifest["options"]["model"])[-1]
                data = json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
            package.writestr(f"{folder.name}/{source.relative_to(folder).as_posix()}", data)
    return write_bytes(path, buffer.getvalue())
