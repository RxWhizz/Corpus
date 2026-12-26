"""Statistics over one or several images, keeping images and samples apart.

Particles of one micrograph are not independent of each other: they share the
calibration, the focus and the region of the grid. Pooling all of them gives the
size distribution, but the spread between images or samples has to be read from the
means of each one, so both are reported.
"""

import numpy as np

__all__ = ["QUANTITIES", "aggregate_statistics", "describe", "quantity_values"]

#: Quantity -> what it is. All are lengths except the ratios.
QUANTITIES = {
    "diameter": "Overall size of each particle: outer major axis, or the core's when there is no outer contour",
    "core_diameter": "Major axis of the core",
    "outer_diameter": "Major axis of the outer contour",
    "shell_thickness": "Half the difference between outer and core major axes, paired particles only",
    "equivalent_diameter": "Diameter of the circle with the same area",
    "aspect_ratio": "Major axis divided by minor axis",
    "decoration_diameter": "Major axis of the decorations, decorated preset only",
}


def describe(values):
    """Descriptive statistics. ``sd`` is the sample one (n-1) and is empty for a single value."""
    data = np.asarray([float(value) for value in values], dtype=float)
    if data.size == 0:
        return {"n": 0}
    mean = float(data.mean())
    sd = float(data.std(ddof=1)) if data.size > 1 else None
    p10, p25, median, p75, p90 = (float(value) for value in np.percentile(data, [10, 25, 50, 75, 90]))
    return {
        "n": int(data.size),
        "mean": mean,
        "sd": sd,
        "cv_percent": 100 * sd / mean if sd is not None and mean else None,
        "median": median,
        "min": float(data.min()),
        "max": float(data.max()),
        "p10": p10,
        "p25": p25,
        "p75": p75,
        "p90": p90,
    }


def quantity_values(record, subset="all"):
    """Values of every quantity in one image record. Missing measurements are left out, never zero."""
    values = {name: [] for name in QUANTITIES}
    for row in record["measurements"]:
        if subset == "ready" and row["review_status"] != "ready":
            continue
        role, inner, outer = row["count_role"], row.get("inner"), row.get("outer")
        if role == "decoration":
            continue
        if inner:
            values["core_diameter"].append(row["inner_major_axis"])
        if outer:
            values["outer_diameter"].append(row["outer_major_axis"])
        if inner and outer and row["shell_thickness_estimate"] > 0:
            values["shell_thickness"].append(row["shell_thickness_estimate"])
        if role == "particle":
            whole = outer or inner
            values["diameter"].append(whole["major_axis"])
            values["equivalent_diameter"].append(whole["equivalent_diameter"])
            values["aspect_ratio"].append(whole["aspect_ratio"])
    if record["shape_preset"] == "decorated" and subset == "all":
        # Decorations carry no review status of their own.
        values["decoration_diameter"] = [
            row["major_axis"] for row in record["class_measurements"] if row["class"] == "Au_decorations"
        ]
    return {name: data for name, data in values.items() if data}


def _describe_all(values):
    return {name: describe(data) for name, data in values.items()}


def _pool(blocks):
    pooled = {}
    for block in blocks:
        for name, data in block.items():
            pooled.setdefault(name, []).extend(data)
    return pooled


def _between(groups):
    """Spread of the group means, one value per image or sample."""
    means = {}
    for block in groups.values():
        for name, data in block.items():
            means.setdefault(name, []).append(float(np.mean(data)))
    return {name: describe(data) for name, data in means.items()}


def aggregate_statistics(records, subset="all"):
    """Pooled, per-image and per-sample statistics of the image records of one run."""
    if subset not in ("all", "ready"):
        raise ValueError("subset must be 'all' or 'ready'.")
    by_image = {record["image"]["id"]: quantity_values(record, subset) for record in records}
    samples = {}
    for record in records:
        if record["image"].get("sample_id"):
            samples.setdefault(record["image"]["sample_id"], []).append(by_image[record["image"]["id"]])
    by_sample = {name: _pool(blocks) for name, blocks in samples.items()}
    return {
        "units": records[0]["units"] if records else None,
        "subset": subset,
        "images": len(records),
        "samples": len(by_sample) or None,
        "pooled": _describe_all(_pool(by_image.values())),
        "by_image": {name: _describe_all(block) for name, block in by_image.items()},
        "by_sample": {name: _describe_all(block) for name, block in by_sample.items()},
        "between_images": _between(by_image) if len(by_image) > 1 else {},
        "between_samples": _between(by_sample) if len(by_sample) > 1 else {},
    }
