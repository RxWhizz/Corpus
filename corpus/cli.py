"""The ``corpus`` command: every operation of :mod:`corpus.api` from a terminal.

It never asks questions. When something only a person can supply is missing, it stops
with a specific exit code and says what is needed. Results go to stdout, as text or,
with ``--json``, as one JSON document; progress and logs go to stderr.
"""

import argparse
import json
import logging
import sys

from corpus import __version__, api
from corpus.errors import CalibrationError, ModelError
from corpus.runs import FORMATS

__all__ = ["EXIT_CODES", "main"]

EXIT_CODES = {
    0: "Done.",
    1: "Failed. The message says why.",
    2: "Wrong command line.",
    3: "The calibration is missing or not valid. Ask the researcher.",
    4: "Batch finished, but some images failed. The rest of the results are valid.",
    5: "The model or the AI runtime is missing or not valid.",
    130: "Cancelled. The finished images of a batch are kept.",
}


def _exit_code_for(error):
    if isinstance(error, CalibrationError):
        return 3
    if isinstance(error, ModelError):
        return 5
    return 1


# --- arguments ----------------------------------------------------------------


def _pair(parser, name, help_text):
    parser.add_argument(name, nargs=2, type=float, metavar=("MIN", "MAX"), help=help_text)


def _add_analysis_options(parser):
    scale = parser.add_argument_group("calibration (one of these; without it sizes in nm are refused)")
    scale.add_argument("--scale", "--scale-nm", dest="scale_nm", type=float, metavar="NM",
                       help="length printed next to the scale bar; alone, the bar is detected and left unconfirmed")
    scale.add_argument("--manual-scale-px", "--scale-px", dest="scale_px", type=float, metavar="PX",
                       help="length of the bar in pixels")
    scale.add_argument("--scale-line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                       help="both ends of the bar in pixels")
    scale.add_argument("--nm-per-px", type=float, help="pixel size, if already known")
    scale.add_argument("--calibration-confirmed", action="store_true",
                       help="a person checked the explicit calibration given here")
    scale.add_argument("--pixel-units", action="store_true", help="no calibration: count and measure in pixels")

    method = parser.add_argument_group("method")
    method.add_argument("--backend", choices=api.CHOICES["backend"], default="classical")
    method.add_argument("--shape-preset", choices=api.CHOICES["shape_preset"], default="generic",
                        help="spheres and pellets pair cores with outer contours (default: generic)")
    method.add_argument("--mode", choices=api.CHOICES["mode"], default="au",
                        help="au: cores or solid particles; sio2: outer contours; both (default: au)")
    method.add_argument("--watershed", choices=("auto", "true", "false"), default="auto",
                        help="separate touching particles (auto: on, except for pellets)")
    method.add_argument("--watershed-min-distance-factor", type=float, default=0.55, metavar="F")
    method.add_argument("--contrast-strategy", choices=("dark_particles", "bright_shells", "manual_gray_range"),
                        default="dark_particles")
    _pair(method, "--gray-range", "grey levels of the particles, with --contrast-strategy manual_gray_range")
    method.add_argument("--include-holes", action="store_true")
    method.add_argument("--include-edges", action="store_true", help="keep particles cut by the image border")

    limits = parser.add_argument_group("limits (set the radii for your sample: they decide what is measured)")
    _pair(limits, "--core-radius-nm", "radius of cores or solid particles")
    _pair(limits, "--outer-radius-nm", "radius of outer contours")
    _pair(limits, "--core-radius-px", "the same in pixels, with --pixel-units")
    _pair(limits, "--outer-radius-px", "the same in pixels, with --pixel-units")
    _pair(limits, "--circularity", "from 0 to 1")
    _pair(limits, "--elongation", "major axis / minor axis, from 1")

    model = parser.add_argument_group("AI (backends ai and hybrid)")
    model.add_argument("--model", help="registered id or path to a .pt file you trust (default: the installed one)")
    model.add_argument("--ai-confidence", type=float, default=0.25)
    model.add_argument("--no-mask-cleanup", action="store_true")
    model.add_argument("--cleanup-opening-fraction", type=float)
    model.add_argument("--no-auto-image-size", action="store_true")
    model.add_argument("--device", default="", help="for example cpu or 0 (default: chosen by Ultralytics)")


def _analysis_options(args):
    names = ("scale_nm", "scale_px", "scale_line", "nm_per_px", "core_radius_nm", "outer_radius_nm", "core_radius_px",
             "outer_radius_px", "circularity", "elongation", "gray_range", "model", "cleanup_opening_fraction")
    values = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    values.update(
        backend=args.backend, shape_preset=args.shape_preset, mode=args.mode,
        watershed={"auto": "auto", "true": True, "false": False}[args.watershed],
        watershed_min_distance_factor=args.watershed_min_distance_factor,
        contrast_strategy=args.contrast_strategy, include_holes=args.include_holes,
        exclude_edges=not args.include_edges, calibration_confirmed=args.calibration_confirmed,
        pixel_units=args.pixel_units, ai_confidence=args.ai_confidence, mask_cleanup=not args.no_mask_cleanup,
        auto_image_size=not args.no_auto_image_size, device=args.device, numbered_overlay=args.numbered,
    )
    return api.AnalysisOptions.from_dict(values)


def _add_output_options(parser, *, required=False):
    parser.add_argument("--output-dir", required=required, default=None if required else "corpus_results",
                        help="folder where a new run_<id> folder is created" + ("" if required else " (default: corpus_results)"))
    parser.add_argument("--format", default="json,csv,jpg,png",
                        help=f"comma-separated: {', '.join(FORMATS)} (default: json,csv,jpg,png)")
    parser.add_argument("--numbered", action="store_true", help="write the object numbers on the annotated image")


def _add_run_options(parser):
    parser.add_argument("--run", required=True, help="folder of the run, or its id together with --output-dir")
    parser.add_argument("--output-dir", help="folder that contains the runs, when --run is an id")


def _add_count_options(parser):
    parser.add_argument("--structure", choices=("any", "paired", "core_only", "outer_only"), default="any")
    parser.add_argument("--review", choices=("all", "ready", "needs_review"), default="all")
    parser.add_argument("--min-diameter", type=float, help="in the units of the run")
    parser.add_argument("--max-diameter", type=float, help="in the units of the run")
    parser.add_argument("--min-confidence", type=float)


def build_parser():
    codes = "\n".join(f"  {code:>3}  {text}" for code, text in EXIT_CODES.items())
    parser = argparse.ArgumentParser(
        prog="corpus",
        description="Nanoparticle segmentation, counting and metrology for TEM images.",
        epilog=f"exit codes:\n{codes}\n\nGuide: https://github.com/RxWhizz/Corpus/blob/main/docs/cli.md",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"corpus {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print one JSON document on stdout, also for errors")
    common.add_argument("--quiet", action="store_true", help="no progress on stderr")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name, function, help_text, group=commands):
        added = group.add_parser(name, parents=[common], help=help_text, description=help_text)
        added.set_defaults(function=function)
        return added

    command("info", _info, "Show the version, methods, limits of use and citation.")

    sub = command("inspect", _inspect, "Describe an image and propose scale bars, without measuring.")
    sub.add_argument("--image", required=True)

    sub = command("analyze", _analyze, "Segment and measure one image.")
    sub.add_argument("--image", required=True)
    sub.add_argument("--sample-id")
    _add_output_options(sub)
    _add_analysis_options(sub)

    sub = command("batch", _batch, "Segment and measure several images in one run.")
    sub.add_argument("--input-dir", help="folder with images; subfolders are not searched")
    sub.add_argument("--image", action="append", help="one image; can be repeated")
    sub.add_argument("--manifest", help="CSV with a column image and, for each one, its calibration and sample_id")
    sub.add_argument("--max-images", type=int, default=1000)
    _add_output_options(sub, required=True)
    _add_analysis_options(sub)

    sub = command("count", _count, "Count particles of a run, or of an image without saving anything.")
    source = sub.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="folder of the run, or its id together with --output-dir")
    source.add_argument("--image", help="measure this image in memory and count")
    sub.add_argument("--output-dir", help="folder that contains the runs, when --run is an id")
    sub.set_defaults(numbered=False)
    _add_count_options(sub)
    _add_analysis_options(sub)

    sub = command("stats", _stats, "Statistics of a finished run.")
    _add_run_options(sub)
    sub.add_argument("--subset", choices=("all", "ready"), default="all")

    sub = command("results", _results, "Summary, files and measurements of a finished run.")
    _add_run_options(sub)
    sub.add_argument("--offset", type=int, default=0)
    sub.add_argument("--limit", type=int, default=50)

    sub = command("export", _export, "Write more formats from a finished run, without measuring again.")
    _add_run_options(sub)
    sub.add_argument("--format", required=True, help=f"comma-separated: {', '.join(FORMATS)}")

    sub = command("validate", _validate, "Compare a run with reference measurements.")
    _add_run_options(sub)
    sub.add_argument("--reference", required=True,
                     help="CSV with image_id, center_x, center_y (px) and reference_*_nm columns")
    sub.add_argument("--reference-name", default="manual", help="how the reference was obtained")
    sub.add_argument("--no-figures", action="store_true")

    models = commands.add_parser("models", help="List or download the official models.")
    actions = models.add_subparsers(dest="action", required=True, metavar="ACTION")
    command("list", _models_list, "Official models, with licence and local state.", actions)
    sub = command("download", _models_download, "Download a model and verify its checksum.", actions)
    sub.add_argument("model", help="id shown by: corpus models list")
    sub.add_argument("--accept-license", metavar="LICENCE", help="repeat the licence of the model to accept it")
    sub.add_argument("--force", action="store_true", help="download again even if it is installed")

    sub = commands.add_parser("mcp", help="Start the MCP server for AI assistants (see docs/mcp.md).", add_help=False)
    sub.add_argument("server_args", nargs=argparse.REMAINDER)
    return parser


# --- commands: each returns (data, text lines, exit code) ----------------------


def _info(args):
    data = api.get_capabilities()
    lines = [f"Corpus {data['corpus_version']}: {data['purpose']}", "", "Methods:"]
    lines += [f"  {name:<10} {text}" for name, text in data["backends"].items()]
    lines += ["", f"AI runtime installed: {'yes' if data['ai_runtime_available'] else 'no'}"]
    lines += [f"Model {row['id']} ({row['license']}): {'installed' if row['installed'] else 'not downloaded'}"
              for row in data["models"]]
    lines += ["", "Limits of use:"] + [f"  - {text}" for text in data["limitations"]]
    lines += ["", "Please cite:"] + [f"  {name:<9} {url}" for name, url in data["citation"].items()]
    return data, lines, 0


def _inspect(args):
    data = api.inspect_image(args.image)
    data["scale_bar"] = api.detect_scale_bar(args.image)
    lines = [
        f"{data['file_name']}: {data['width']} x {data['height']} px, {data['format']} {data['pixel_type']}",
        f"Grey levels: mean {data['gray_levels']['mean']:.1f}, SD {data['gray_levels']['sd']:.1f}",
    ]
    for row in data["scale_bar"]["candidates"]:
        lines.append(f"Possible scale bar: {row['width_px']:g} px at ({row['x']}, {row['y']}), confidence {row['confidence']}")
    lines += _warning_lines(data["warnings"] + data["scale_bar"]["warnings"])
    return data, lines, 0


def _warning_lines(warnings):
    lines = []
    for warning in warnings:
        if isinstance(warning, dict):
            images = warning["images"]
            where = f" [{', '.join(images[:5])}{', ...' if len(images) > 5 else ''}]" if images else ""
            warning = warning["message"] + where
        lines.append(f"Warning: {warning}")
    return lines


def _summary_lines(data):
    units = data["units"]
    lines = [
        f"Run {data['run_id']}: {data['status']}",
        f"Images: {data['images']['analysed']} analysed, {data['images']['failed']} failed, "
        f"{data['images']['skipped']} skipped",
        f"Particles: {data['particle_count']} (automatic checks passed: {data['ready_count']}, "
        f"to review: {data['needs_review_count']})",
        f"Calibration: {', '.join(data['calibration_states']) or 'none'}",
    ]
    for name, block in data["statistics"]["pooled"].items():
        if name in ("equivalent_diameter", "aspect_ratio"):
            continue
        spread = f", SD {block['sd']:.4g}" if block["sd"] is not None else ""
        lines.append(f"  {name}: mean {block['mean']:.4g} {units}{spread}, n = {block['n']}")
    lines += [f"Error in {row['file_name']}: {row['message']}" for row in data["errors"]]
    return lines + _warning_lines(data["warnings"]) + [f"Results: {data['run_dir']}"]


def _analyze(args):
    result = api.analyze_image(args.image, output_dir=args.output_dir, formats=args.format, sample_id=args.sample_id,
                               options=_analysis_options(args))
    data = result.to_dict()
    return data, _summary_lines(data), 0


def _batch(args):
    def progress(done, total, name):
        if not args.quiet and name:
            print(f"[{done + 1}/{total}] {name}", file=sys.stderr, flush=True)

    result = api.analyze_batch(args.image, input_dir=args.input_dir, manifest=args.manifest, output_dir=args.output_dir,
                               formats=args.format, options=_analysis_options(args), max_images=args.max_images,
                               on_progress=progress)
    data = result.to_dict()
    code = {"completed": 0, "completed_with_errors": 4, "cancelled": 130}.get(data["status"], 1)
    return data, _summary_lines(data), code


def _count(args):
    run = args.run or api.analyze_image(args.image, options=_analysis_options(args))
    data = api.count_particles(run, output_dir=args.output_dir, structure=args.structure, review=args.review,
                               min_diameter=args.min_diameter, max_diameter=args.max_diameter,
                               min_confidence=args.min_confidence)
    lines = [
        f"{data['particle_count']} particles (automatic checks passed: {data['ready_count']}, "
        f"to review: {data['needs_review_count']})"
    ]
    return data, lines + _warning_lines(data["warnings"]), 0


def _stats(args):
    data = api.get_statistics(args.run, output_dir=args.output_dir, subset=args.subset)
    lines = [f"{data['images']} image(s), subset: {data['subset']}"]
    for name, block in data["pooled"].items():
        units = "" if name == "aspect_ratio" else f" {data['units']}"
        spread = f"SD {block['sd']:.4g}, " if block["sd"] is not None else ""
        lines.append(f"  {name}: n = {block['n']}, mean {block['mean']:.4g}{units}, {spread}median {block['median']:.4g}, "
                     f"range {block['min']:.4g}-{block['max']:.4g}")
    return data, lines + [f"Note: {note}" for note in data["notes"]] + _warning_lines(data["warnings"]), 0


def _results(args):
    data = api.get_results(args.run, output_dir=args.output_dir, offset=args.offset, limit=args.limit)
    lines = _summary_lines(data) + [f"  {entry['name']}" for entry in data["artifacts"]]
    return data, lines, 0


def _export(args):
    data = api.export_results(args.run, args.format, output_dir=args.output_dir)
    return data, [entry["path"] for entry in data["artifacts"]], 0


def _validate(args):
    data = api.validate_measurements(args.run, args.reference, output_dir=args.output_dir,
                                     reference_name=args.reference_name, figures=not args.no_figures)
    lines = []
    for name, block in data["quantities"].items():
        counts, metrics = block["counts"], block["metrics"]
        error = f", mean absolute error {metrics['mae']:.3g} nm" if metrics else ""
        lines.append(f"{name}: {counts['matched_particles']} of {counts['reference_particles']} reference particles "
                     f"matched, {counts['extra_in_corpus']} extra{error}")
    return data, lines + _warning_lines(data["warnings"]) + [entry["path"] for entry in data["artifacts"]], 0


def _models_list(args):
    data = {"ok": True, "models": api.list_models()}
    lines = []
    for row in data["models"]:
        lines += [
            f"{row['id']}: {row['name']} ({row['architecture']}), licence {row['license']}",
            f"  {'installed' if row['installed'] else 'not downloaded'}; {row['url']}",
            f"  {row['intended_use']}",
            f"  Limits: {row['limitations']}",
        ]
        if row.get("problem"):
            lines.append(f"  Problem: {row['problem']}")
    return data, lines, 0


def _models_download(args):
    data = {"ok": True, **api.download_model(args.model, accept_license=args.accept_license, force=args.force)}
    state = "Downloaded and verified" if data["downloaded"] else "Already installed and verified"
    return data, [f"{state}: {data['path']}", f"SHA-256: {data['sha256']}"], 0


# --- entry point ---------------------------------------------------------------


def _print_json(data):
    # ASCII output survives any console encoding, Windows code pages included.
    print(json.dumps(data, indent=2))


def main(argv=None):
    """Run the command and return its exit code."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["mcp"]:
        from corpus.mcp.server import main as serve

        return serve(argv[1:])

    args = build_parser().parse_args(argv)
    logging.basicConfig(stream=sys.stderr, format="%(levelname)s: %(message)s", force=True,
                        level=logging.ERROR if args.quiet else logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        data, lines, code = args.function(args)
    except Exception as error:  # with --json, stdout must hold a document whatever happens
        record = api.error_record(error)
        if args.json:
            _print_json({"ok": False, "error": record})
        else:
            print(f"Error: {record['message']}", file=sys.stderr)
            if record.get("hint"):
                print(f"Hint: {record['hint']}", file=sys.stderr)
        return _exit_code_for(error)
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130
    if args.json:
        _print_json(data)
    else:
        print("\n".join(lines))
    return code
