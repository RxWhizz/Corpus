"""How detections become a particle count.

A core-shell particle leaves up to two detections, a core and an outer contour.
Counting detections would count it twice, so every object gets one role:

- ``particle``: an outer contour, a core paired with one, or a core found alone.
- ``nested_core``: an unpaired core whose centre lies inside the outer contour of
  another object. It belongs to a particle that is already counted.
- ``decoration``: a small particle of the ``decorated`` preset that sits on no
  carrier. It is only counted as a particle when just the decorations are measured.
"""

import cv2

__all__ = ["COUNTING_RULES", "assign_count_roles", "count_objects", "select_objects"]

COUNTING_RULES = (
    "A paired core and outer contour count as one particle.",
    "An unpaired core inside another object's outer contour is not counted again (nested_core).",
    "A core or an outer contour found alone counts as one particle and is marked for review.",
    "In the decorated preset, carriers are the particles and decorations are reported apart.",
    "Particles cut by the image border are left out unless exclude_edges is off.",
    "Detections outside the size and shape limits are not included.",
)


def _center_inside(row, others):
    point = (float(row["center_x"]), float(row["center_y"]))
    return any(
        cv2.pointPolygonTest(contour, point, False) >= 0 for other, contour in others if other is not row
    )


def assign_count_roles(objects, mode):
    """Set ``count_role`` on every object row. Needs the contours, so it runs right after measuring."""
    outers = [
        (row, row["outer"].contour)
        for row in objects
        if row.get("outer") and getattr(row["outer"], "contour", None) is not None
    ]
    for row in objects:
        role = "particle"
        if row["preset"] == "decorated" and not row.get("outer"):
            role = "particle" if mode == "au" else "decoration"
        elif row.get("inner") and not row.get("outer") and _center_inside(row, outers):
            role = "nested_core"
        row["count_role"] = role
    return objects


def _structure(row):
    if row.get("inner") and row.get("outer"):
        return "paired"
    return "core_only" if row.get("inner") else "outer_only"


def select_objects(objects, *, structure="any", review="all", min_diameter=None, max_diameter=None,
                   min_confidence=None, exclude_flags=()):
    """The particles that meet every criterion. Diameters use the units of the run."""
    chosen = []
    for row in objects:
        if row["count_role"] != "particle":
            continue
        if structure != "any" and _structure(row) != structure:
            continue
        if review != "all" and row["review_status"] != review:
            continue
        diameter = row["outer_major_axis"] or row["inner_major_axis"]
        if min_diameter is not None and diameter < min_diameter:
            continue
        if max_diameter is not None and diameter > max_diameter:
            continue
        if min_confidence is not None and row["confidence_score"] < min_confidence:
            continue
        if set(exclude_flags) & set(row["flags"]):
            continue
        chosen.append(row)
    return chosen


def count_objects(objects, particles=None):
    """Counts of ``particles`` (all of them by default) and of what was left out of them."""
    if particles is None:
        particles = select_objects(objects)
    ready = sum(1 for row in particles if row["review_status"] == "ready")
    structures = [_structure(row) for row in particles]
    return {
        "particle_count": len(particles),
        "ready_count": ready,
        "needs_review_count": len(particles) - ready,
        "paired": structures.count("paired"),
        "core_only": structures.count("core_only"),
        "outer_only": structures.count("outer_only"),
        "nested_cores_not_counted": sum(1 for row in objects if row["count_role"] == "nested_core"),
        "unassigned_decorations_not_counted": sum(1 for row in objects if row["count_role"] == "decoration"),
        "decorations_on_carriers": sum(row.get("decoration_count", 0) for row in objects),
    }
