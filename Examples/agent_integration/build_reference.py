"""Write the exact geometry of the demo images as a reference table for ``corpus validate``.

    python Examples/agent_integration/build_reference.py reference.csv
"""

import csv
import json
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1] / "demo_dataset"
COLUMNS = ["image_id", "particle_id", "center_x", "center_y", "reference_diameter_nm", "reference_core_nm",
           "reference_outer_nm", "reference_shell_nm", "morphology"]


def reference_rows():
    truth = json.loads((DEMO / "ground_truth.json").read_text(encoding="utf-8"))
    for image, entry in sorted(truth.items()):
        for particle in entry["particles"]:
            row = {
                "image_id": f"{image}.png",
                "particle_id": particle["particle_id"],
                "center_x": particle["center"][0],
                "center_y": particle["center"][1],
                "reference_diameter_nm": particle.get("outer_diameter_nm") or particle.get("core_diameter_nm"),
                "morphology": entry["morphology"],
            }
            if particle["kind"] == "core_shell":
                row.update(
                    reference_core_nm=particle["core_diameter_nm"],
                    reference_outer_nm=particle["outer_diameter_nm"],
                    reference_shell_nm=particle["shell_thickness_nm"],
                )
            yield row


def main(target):
    with Path(target).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(reference_rows())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reference.csv")
