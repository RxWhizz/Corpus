"""Names, descriptions and typed parameters of the MCP tools. Needs the ``mcp`` package."""

import contextlib
import json
import logging
import threading
from functools import partial
from typing import Annotated, Any, Literal

import anyio
import anyio.from_thread
import anyio.to_thread
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ResourceError
from mcp.server.mcpserver.tools import Tool
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from corpus.api import error_record
from corpus.errors import CorpusError

__all__ = ["build_tools", "register_resources"]

log = logging.getLogger("corpus.mcp")


class ToolResponse(BaseModel):
    """What every tool returns as structured content, besides its own fields."""

    model_config = ConfigDict(extra="allow")

    ok: bool = Field(description="False when the operation did not produce results")
    warnings: list[Any] = Field(default_factory=list, description="Scientific caveats to pass on to the user")
    artifacts: list[dict[str, Any]] = Field(default_factory=list, description="Files written, with path and resource uri")
    run_id: str | None = Field(default=None, description="Pass it to the other tools to reuse this analysis")


Response = Annotated[CallToolResult, ToolResponse]

ImagePath = Annotated[str, Field(description="Image file (png, jpg, tif, bmp) inside a folder the server may read")]
RunId = Annotated[str, Field(description="run_id returned by analyze_image or analyze_batch")]
ImageId = Annotated[str | None, Field(description="Only this image of the run, for example image_001")]
Limits = Annotated[list[float] | None, Field(min_length=2, max_length=2)]
Formats = Annotated[
    list[Literal["json", "csv", "jpg", "png", "coco", "figures", "zip"]] | None,
    Field(description="Files to write. Default: json, csv, jpg (annotated image) and png (masks). Also coco, figures, zip"),
]

# Options shared by analyze_image and analyze_batch.
Backend = Annotated[
    Literal["classical", "ai", "hybrid"],
    Field(description="classical: deterministic, no model. ai and hybrid need a downloaded model and human review"),
]
Preset = Annotated[
    Literal["generic", "spheres", "pellets", "decorated"],
    Field(description="spheres: core-shell spheres. pellets: core-shell rods. decorated: carriers with small particles. "
                      "generic: isolated particles, does not pair cores with outer contours"),
]
Mode = Annotated[
    Literal["au", "sio2", "both"],
    Field(description="au: dark cores or solid particles. sio2: outer contours. both: needed for shell thickness"),
]
ScaleNm = Annotated[
    float | None,
    Field(gt=0, description="Length printed next to the scale bar, in nm. It must come from the user, never from a guess. "
                            "Alone, the bar is detected automatically and the result stays unconfirmed"),
]
ScalePx = Annotated[float | None, Field(gt=0, description="Length of the scale bar in pixels")]
ScaleLine = Annotated[
    list[float] | None,
    Field(min_length=4, max_length=4, description="Both ends of the scale bar in pixels: [x1, y1, x2, y2]"),
]
NmPerPx = Annotated[float | None, Field(gt=0, description="Pixel size, if the user knows it. Instead of the scale bar")]
Confirmed = Annotated[
    bool, Field(description="True only if a person checked both the length in nm and the length in pixels")
]
PixelUnits = Annotated[
    bool,
    Field(description="Measure in pixels, without calibration. The classical and hybrid methods then need the radius limits in px"),
]
CoreNm = Annotated[Limits, Field(description="[min, max] radius of the cores or solid particles, in nm. Set it for the sample")]
OuterNm = Annotated[Limits, Field(description="[min, max] radius of the outer contours, in nm. Set it for the sample")]
CorePx = Annotated[Limits, Field(description="[min, max] radius of the cores in pixels, only with pixel_units")]
OuterPx = Annotated[Limits, Field(description="[min, max] radius of the outer contours in pixels, only with pixel_units")]
Circularity = Annotated[Limits, Field(description="[min, max] circularity, from 0 to 1")]
Elongation = Annotated[Limits, Field(description="[min, max] major axis / minor axis, from 1")]
Watershed = Annotated[Literal["auto", "true", "false"], Field(description="Separate touching particles. auto: on except for pellets")]
Contrast = Annotated[
    Literal["dark_particles", "bright_shells", "manual_gray_range"],
    Field(description="How the classical method tells particles from background"),
]
GrayRange = Annotated[Limits, Field(description="[min, max] grey level of the particles, only with manual_gray_range")]
ExcludeEdges = Annotated[bool, Field(description="Leave out particles cut by the image border")]
Model = Annotated[str | None, Field(description="Id from list_models. Default: the one that is installed")]
Confidence = Annotated[float, Field(ge=0, le=1, description="Confidence threshold of the model")]


def _content(data):
    return TextContent(type="text", text=json.dumps(data, ensure_ascii=False, separators=(",", ":")))


def _failure(error):
    data = {"ok": False, "error": error_record(error), "warnings": [], "artifacts": []}
    return CallToolResult(content=[_content(data)], structured_content=data, is_error=True)


async def _call(service, function, ctx=None, **arguments):
    """Run a blocking operation in a thread, with a time limit, cancellation and progress."""
    stop = threading.Event()
    if ctx is not None:
        arguments["should_cancel"] = stop.is_set
    try:
        with anyio.fail_after(service.config.timeout_s):
            data = await anyio.to_thread.run_sync(partial(function, **arguments), abandon_on_cancel=True)
    except TimeoutError:
        error = CorpusError(f"The operation took more than {service.config.timeout_s:g} s and was stopped.")
        error.code = "limit_exceeded"
        return _failure(error)
    except Exception as error:
        return _failure(error)
    finally:
        # Also reached when the client cancels: the thread stops before the next image.
        stop.set()
    return CallToolResult(content=[_content(data)], structured_content=data, is_error=not data["ok"])


def _progress(ctx):
    """A callback for the worker thread. Progress is a courtesy: losing it never fails the analysis."""

    def report(done, total, name):
        with contextlib.suppress(Exception):
            anyio.from_thread.run(ctx.report_progress, done, total, f"{done}/{total} {name}".strip())

    return report


def _options(**given):
    """Tool parameters as :class:`corpus.schemas.AnalysisOptions` fields, without the ones left out."""
    given["watershed"] = {"auto": "auto", "true": True, "false": False}[given["watershed"]]
    return {name: value for name, value in given.items() if value is not None}


def build_tools(service):
    """The tools of the server, bound to one :class:`~corpus.mcp.service.CorpusService`."""

    async def get_capabilities() -> Response:
        """Say what this Corpus installation can do: methods, presets, formats, folders it may read, counting rules,
        scientific limitations and how to cite it. Call it first if unsure whether Corpus fits the task."""
        return await _call(service, service.get_capabilities)

    async def inspect_image(image_path: ImagePath) -> Response:
        """Describe an image (size, format, grey levels, possible problems) without measuring particles."""
        return await _call(service, service.inspect_image, image_path=image_path)

    async def detect_scale_bar(
        image_path: ImagePath,
        max_candidates: Annotated[int, Field(ge=1, le=50)] = 5,
    ) -> Response:
        """Propose where the scale bar is and how many pixels it spans. It cannot read its length in nm: ask the user
        for the number printed next to the bar, and to confirm the candidate."""
        return await _call(service, service.detect_scale_bar, image_path=image_path, max_candidates=max_candidates)

    async def analyze_image(
        ctx: Context,
        image_path: ImagePath,
        backend: Backend = "classical",
        shape_preset: Preset = "generic",
        mode: Mode = "au",
        scale_nm: ScaleNm = None,
        scale_px: ScalePx = None,
        scale_line: ScaleLine = None,
        nm_per_px: NmPerPx = None,
        calibration_confirmed: Confirmed = False,
        pixel_units: PixelUnits = False,
        core_radius_nm: CoreNm = None,
        outer_radius_nm: OuterNm = None,
        core_radius_px: CorePx = None,
        outer_radius_px: OuterPx = None,
        circularity: Circularity = None,
        elongation: Elongation = None,
        watershed: Watershed = "auto",
        contrast_strategy: Contrast = "dark_particles",
        gray_range: GrayRange = None,
        exclude_edges: ExcludeEdges = True,
        model: Model = None,
        ai_confidence: Confidence = 0.25,
        sample_id: Annotated[str | None, Field(description="Name of the sample the image belongs to")] = None,
        formats: Formats = None,
        include_preview: Annotated[bool, Field(description="Return a reduced copy of the annotated image to check it")] = True,
    ) -> Response:
        """Segment one image and measure its particles: diameters, core-shell pairs, shell thickness, count.

        Needs a calibration from the user (scale_nm with scale_px or scale_line, or nm_per_px) or an explicit
        pixel_units. Without it, the answer is a calibration_required error that says what to ask. Writes a new run
        folder with JSON, CSV, the annotated JPG and PNG masks, and returns a summary and a run_id. Look at the
        annotated image, and pass the warnings on: results are automatic detections that a person has to review."""
        options = _options(
            backend=backend, shape_preset=shape_preset, mode=mode, scale_nm=scale_nm, scale_px=scale_px,
            scale_line=scale_line, nm_per_px=nm_per_px, calibration_confirmed=calibration_confirmed,
            pixel_units=pixel_units, core_radius_nm=core_radius_nm, outer_radius_nm=outer_radius_nm,
            core_radius_px=core_radius_px, outer_radius_px=outer_radius_px, circularity=circularity,
            elongation=elongation, watershed=watershed, contrast_strategy=contrast_strategy, gray_range=gray_range,
            exclude_edges=exclude_edges, model=model, ai_confidence=ai_confidence,
        )
        result = await _call(service, service.analyze_image, ctx, image_path=image_path, options=options,
                             formats=formats, sample_id=sample_id)
        return await _with_preview(result, "image_001") if include_preview else result

    async def analyze_batch(
        ctx: Context,
        image_paths: Annotated[list[str] | None, Field(description="Image files")] = None,
        input_dir: Annotated[str | None, Field(description="Folder of images. Its subfolders are not searched")] = None,
        manifest_path: Annotated[
            str | None,
            Field(description="CSV with a column image and, for each one, sample_id, scale_nm, scale_px, scale_line, "
                              "nm_per_px, calibration_confirmed, shape_preset, mode or radius limits (written 5;40)"),
        ] = None,
        backend: Backend = "classical",
        shape_preset: Preset = "generic",
        mode: Mode = "au",
        scale_nm: ScaleNm = None,
        scale_px: ScalePx = None,
        nm_per_px: NmPerPx = None,
        calibration_confirmed: Confirmed = False,
        pixel_units: PixelUnits = False,
        core_radius_nm: CoreNm = None,
        outer_radius_nm: OuterNm = None,
        core_radius_px: CorePx = None,
        outer_radius_px: OuterPx = None,
        circularity: Circularity = None,
        elongation: Elongation = None,
        watershed: Watershed = "auto",
        contrast_strategy: Contrast = "dark_particles",
        gray_range: GrayRange = None,
        exclude_edges: ExcludeEdges = True,
        model: Model = None,
        ai_confidence: Confidence = 0.25,
        formats: Formats = None,
    ) -> Response:
        """Measure several images in one run. The options here apply to every image that the manifest does not override.

        Give a common calibration only if all images share magnification and size; otherwise use a manifest. An image
        that fails is reported and the rest continue. Statistics tell particles, images and samples apart."""
        options = _options(
            backend=backend, shape_preset=shape_preset, mode=mode, scale_nm=scale_nm, scale_px=scale_px,
            nm_per_px=nm_per_px, calibration_confirmed=calibration_confirmed, pixel_units=pixel_units,
            core_radius_nm=core_radius_nm, outer_radius_nm=outer_radius_nm, core_radius_px=core_radius_px,
            outer_radius_px=outer_radius_px, circularity=circularity, elongation=elongation, watershed=watershed,
            contrast_strategy=contrast_strategy, gray_range=gray_range, exclude_edges=exclude_edges, model=model,
            ai_confidence=ai_confidence,
        )
        return await _call(service, service.analyze_batch, ctx, image_paths=image_paths, input_dir=input_dir,
                           manifest_path=manifest_path, options=options, formats=formats, on_progress=_progress(ctx))

    async def count_particles(
        run_id: RunId,
        image_id: ImageId = None,
        structure: Annotated[
            Literal["any", "paired", "core_only", "outer_only"], Field(description="paired: core and outer contour found")
        ] = "any",
        review: Annotated[
            Literal["all", "ready", "needs_review"], Field(description="ready: passed the automatic checks, not a human review")
        ] = "all",
        min_diameter: Annotated[float | None, Field(ge=0, description="In the units of the run")] = None,
        max_diameter: Annotated[float | None, Field(gt=0, description="In the units of the run")] = None,
        min_confidence: Annotated[float | None, Field(ge=0, le=1)] = None,
        exclude_flags: Annotated[list[str] | None, Field(description="Leave out objects with any of these flags")] = None,
    ) -> Response:
        """Count the particles of a finished analysis under explicit criteria, without measuring again. A core and its
        outer contour are one particle. Analyse the image first to get a run_id."""
        return await _call(
            service, service.count_particles, run_id=run_id, image_id=image_id, structure=structure, review=review,
            min_diameter=min_diameter, max_diameter=max_diameter, min_confidence=min_confidence,
            exclude_flags=tuple(exclude_flags or ()),
        )

    async def get_statistics(
        run_id: RunId,
        image_id: ImageId = None,
        subset: Annotated[Literal["all", "ready"], Field(description="ready: only what passed the automatic checks")] = "all",
        group_by: Annotated[Literal["run", "image", "sample"], Field(description="Add the statistics of each image or sample")] = "run",
    ) -> Response:
        """Mean, SD, median, percentiles and n of every measured size of a finished analysis, without measuring again."""
        return await _call(service, service.get_statistics, run_id=run_id, image_id=image_id, subset=subset, group_by=group_by)

    async def get_results(
        run_id: RunId,
        image_id: ImageId = None,
        offset: Annotated[int, Field(ge=0)] = 0,
        limit: Annotated[int, Field(ge=0, le=200, description="Rows of measurements per page")] = 25,
        include_preview: Annotated[bool, Field(description="Return the annotated image; needs image_id")] = False,
    ) -> Response:
        """Summary, files and one page of the individual measurements of a finished analysis."""
        result = await _call(service, service.get_results, run_id=run_id, image_id=image_id, offset=offset, limit=limit)
        return await _with_preview(result, image_id) if include_preview and image_id else result

    async def export_results(
        run_id: RunId,
        formats: Annotated[
            list[Literal["csv", "jpg", "png", "coco", "figures", "zip"]],
            Field(min_length=1, description="png: masks. coco: annotations. figures: size histograms. zip: everything"),
        ],
    ) -> Response:
        """Write more formats from a finished analysis into its folder, without measuring again."""
        return await _call(service, service.export_results, run_id=run_id, formats=formats)

    async def validate_measurements(
        run_id: RunId,
        reference_path: Annotated[
            str,
            Field(description="CSV with image_id (file name), center_x, center_y (px) and any of reference_diameter_nm, "
                              "reference_core_nm, reference_outer_nm, reference_shell_nm"),
        ],
        reference_name: Annotated[str, Field(max_length=200, description="How the reference was obtained")] = "manual",
    ) -> Response:
        """Compare a finished analysis with reference measurements made by a person: recall, precision, bias and error.
        Particles are paired by position. Writes a report into the run."""
        return await _call(service, service.validate_measurements, run_id=run_id, reference_path=reference_path,
                           reference_name=reference_name)

    async def list_models() -> Response:
        """Official segmentation models: licence, classes, intended use, limitations and whether they are installed."""
        return await _call(service, service.list_models)

    async def download_model(
        model_id: Annotated[str, Field(description="Id from list_models")],
        accept_license: Annotated[
            str | None, Field(description="Licence of the model, exactly as listed. Only after the user agreed to it")
        ] = None,
    ) -> Response:
        """Download an official model from Zenodo and verify its checksum. The only tool that uses the network. Ask the
        user first: the weights have their own licence, separate from Corpus."""
        return await _call(service, service.download_model, model_id=model_id, accept_license=accept_license)

    async def _with_preview(result, image_id):
        if result.is_error:
            return result
        with contextlib.suppress(CorpusError):
            data = await anyio.to_thread.run_sync(service.preview, result.structured_content["run_id"], image_id)
            if data:
                result.content.append(ImageContent(type="image", data=data, mime_type="image/jpeg"))
        return result

    reads = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    writes = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
    repeats = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
    network = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True)
    return [
        _strict(function, title, annotations)
        for function, title, annotations in (
            (get_capabilities, "What Corpus can do", reads),
            (inspect_image, "Inspect an image", reads),
            (detect_scale_bar, "Propose scale bars", reads),
            (analyze_image, "Measure one image", writes),
            (count_particles, "Count particles", reads),
            (analyze_batch, "Measure several images", writes),
            (get_statistics, "Size statistics", reads),
            (get_results, "Read results", reads),
            (export_results, "Export results", repeats),
            (validate_measurements, "Compare with a reference", repeats),
            (list_models, "Official models", reads),
            (download_model, "Download a model", network),
        )
    ]


def _strict(function, title, annotations):
    """A tool that rejects parameters it does not know.

    By default the SDK ignores them. A misspelt size limit would then be dropped
    silently and change the measurement.
    """
    tool = Tool.from_function(function, title=title, annotations=annotations)
    arguments = tool.fn_metadata.arg_model
    arguments.model_config["extra"] = "forbid"
    arguments.model_rebuild(force=True)
    tool.parameters = {**tool.parameters, "additionalProperties": False}
    return tool


def register_resources(server, service):
    """Serve the files of a run as ``corpus://runs/{run_id}/{name}``, one template per type of file."""

    def register(extension, mime_type):
        def read(run_id, name):
            try:
                data = service.resource(run_id, f"{name}.{extension}")
            except CorpusError as error:
                raise ResourceError(str(error)) from error
            return data.decode("utf-8") if mime_type in ("application/json", "text/csv") else data

        @server.resource(
            f"corpus://runs/{{run_id}}/{{+name}}.{extension}", name=f"run_{extension}", mime_type=mime_type,
            title=f"{extension.upper()} file of a run",
            description="File of a finished analysis, named as in the artifacts of the tool answers",
        )
        async def run_file(run_id: str, name: str):
            return await anyio.to_thread.run_sync(read, run_id, name)

    for extension, mime_type in (
        ("json", "application/json"), ("csv", "text/csv"), ("jpg", "image/jpeg"), ("png", "image/png"),
        ("zip", "application/zip"),
    ):
        register(extension, mime_type)
