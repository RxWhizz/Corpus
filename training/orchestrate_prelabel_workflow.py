# ruff: noqa: F704, F821
"""Dynamic `run_workflow` orchestrator for parallel visual pre-labeling of TEM sheets.

Reads `agent_sheets/index.json` created by `training/agent_labels.py sheets`, fans out
multimodal `flash` agents in parallel under `with_budget`, validates their structured
decisions, writes them under `agent_decisions/`, and prints a concise summary.

Expected `args` dict when invoked via `run_workflow(ScriptPath=..., Args=...)`:
    {
        "package_dir": "/abs/path/to/label_studio_package",
        "sheets_dir": "/abs/path/to/agent_sheets",
        "decisions_dir": "/abs/path/to/agent_decisions",
        "default_material": "au_sio2",
        "batch_size": 8,
        "max_tokens": 1200000,
        "max_seconds": 600
    }
"""

import json
from pathlib import Path

package_dir = Path(args["package_dir"])
sheets_dir = Path(args["sheets_dir"])
decisions_dir = Path(args["decisions_dir"])
default_material = args.get("default_material", "au_sio2")
batch_size = int(args.get("batch_size", 8))
max_tokens = int(args.get("max_tokens", 1_500_000))
max_seconds = int(args.get("max_seconds", 600))

decisions_dir.mkdir(parents=True, exist_ok=True)
index = json.loads((sheets_dir / "index.json").read_text(encoding="utf-8"))
detailed = index.get("detailed", [])
grids = index.get("grids", [])

DECISION_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "image_id": {"type": "string"},
            "choice": {
                "type": "string",
                "enum": ["core_shell_candidate", "not_core_shell", "decorated_or_other", "needs_review"],
            },
            "material": {"type": "string"},
            "keep": {"type": "array", "items": {"type": "integer"}},
            "add": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "outer": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "core": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                    },
                    "required": ["outer", "core"],
                },
            },
            "scale_hint_nm": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["image_id", "choice", "material", "keep"],
    },
}


def chunks(seq, size):
    return [seq[k : k + size] for k in range(0, len(seq), size)]


detailed_batches = chunks(detailed, batch_size)
grid_batches = chunks(grids, 3)

phase("Inspect detailed proposal sheets")
log(f"Package: {package_dir} | detailed={len(detailed)} ({len(detailed_batches)} batches) | grids={len(grids)} ({len(grid_batches)} batches)")


def build_detailed_prompt(batch):
    lines = [
        "You are a TEM nanoparticle microscopy reviewer for Corpus.",
        "Inspect EVERY numbered sheet image listed below using read_file (MediaResolution='medium').",
        "Each sheet shows: LEFT = original micrograph with pixel rulers; RIGHT = proposed Au_core (red) + SiO2_outer (cyan) pairs numbered 0..N-1.",
        "Rules:",
        "- Choose 'core_shell_candidate' ONLY if the image is a real TEM/STEM micrograph showing particles with BOTH a distinct darker core AND a surrounding lighter shell (core-shell).",
        "- For 'core_shell_candidate', `keep` must list the 0-based indices of accurate core+shell pairs (must be non-empty unless you also provide valid `add` boxes `[x0,y0,x1,y1]` in pixel coordinates from the ruler with core strictly inside outer).",
        "- If a sheet is a graph, schematic, spectrum, cell tissue, SEM without visible core-shell, or solid particles without shell: choose 'not_core_shell' with `keep: []` and `add: []`.",
        "- If decorated nanoparticles (many small dark dots on a large silica sphere) or ambiguous non-core-shell: choose 'decorated_or_other' with `keep: []`.",
        "- Set `material` to a concise label like 'au_sio2', 'au_nanorod_sio2', 'au_nanostar_sio2', 'ag_sio2', 'fe3o4_sio2', 'au_tio2', or 'unknown' (default hint: " + default_material + ").",
        "- If a scale bar with a legible number is visible (e.g. '50 nm', '100 nm'), put it in `scale_hint_nm`, else empty string.",
        "- Return ONE decision object per image_id listed below, no missing IDs and no extra IDs.",
        "",
        "Sheets to inspect:",
    ]
    for item in batch:
        lines.append(f"- image_id={item['image_id']} | pairs=0..{item['pairs'] - 1} | path={sheets_dir / item['sheet']}")
    return "\n".join(lines)


def build_grid_prompt(batch):
    lines = [
        "You are a TEM nanoparticle microscopy reviewer for Corpus.",
        "Inspect EVERY 4x3 contact-sheet grid image listed below using read_file (MediaResolution='medium').",
        "Each cell shows a candidate image labeled at top-left with the last 4 characters of its image_id (no initial proposals exist, so `keep` MUST be `[]`).",
        "Rules:",
        "- If a cell is a graph, chart, schematic, table, non-TEM, or bare/solid particles with NO visible core-shell structure: choose 'not_core_shell', `keep: []`, `add: []`.",
        "- If a cell clearly shows real core-shell TEM particles that SAM missed completely: choose 'needs_review' (so a human inspects it in the web app), `keep: []`, `add: []`, and note why.",
        "- If decorated particles (small dots on carrier): choose 'decorated_or_other', `keep: []`, `add: []`.",
        "- Return ONE decision object for EVERY image_id listed below (no missing IDs).",
        "",
        "Grids to inspect:",
    ]
    for item in batch:
        lines.append(f"- grid={sheets_dir / item['sheet']} | image_ids={json.dumps(item['image_ids'])}")
    return "\n".join(lines)


async def run_all(scope):
    det_results = []
    if detailed_batches:
        det_results = await parallel(
            list(enumerate(detailed_batches)),
            lambda pair: agent(
                build_detailed_prompt(pair[1]),
                schema=DECISION_SCHEMA,
                role=f"Visual Reviewer D{pair[0] + 1}",
                model="flash",
            ),
        )

    phase("Inspect contact-sheet grids")
    grid_results = []
    if grid_batches:
        grid_results = await parallel(
            list(enumerate(grid_batches)),
            lambda pair: agent(
                build_grid_prompt(pair[1]),
                schema=DECISION_SCHEMA,
                role=f"Grid Screener G{pair[0] + 1}",
                model="flash",
            ),
        )
    log("Tokens spent:", tokens_used(scope)["total_tokens"])
    return det_results, grid_results


det_results, grid_results = await with_budget(
    run_all,
    max_tokens=max_tokens,
    max_agents=len(detailed_batches) + len(grid_batches) + 2,
    max_seconds=max_seconds,
)

phase("Write decision files")
all_decisions = []
for idx, batch_out in enumerate(det_results):
    out_file = decisions_dir / f"detailed_{idx:02d}.json"
    out_file.write_text(json.dumps(batch_out, indent=1), encoding="utf-8")
    all_decisions.extend(batch_out)

for idx, batch_out in enumerate(grid_results):
    out_file = decisions_dir / f"grid_{idx:02d}.json"
    out_file.write_text(json.dumps(batch_out, indent=1), encoding="utf-8")
    all_decisions.extend(batch_out)

counts = {}
for dec in all_decisions:
    counts[dec["choice"]] = counts.get(dec["choice"], 0) + 1
log("Decisions written:", len(all_decisions), counts)
print(json.dumps({"total": len(all_decisions), "counts": counts, "decisions_dir": str(decisions_dir)}))
