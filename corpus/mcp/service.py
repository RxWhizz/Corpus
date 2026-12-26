"""Operations behind the MCP tools, with the access rules of the server.

The rules do not depend on the transport. A later HTTP server can create one
:class:`CorpusService` per user, each with its own folders and limits.
"""

import base64
import contextlib
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from corpus import api
from corpus.batch import BatchItem, collect_items
from corpus.errors import AccessDeniedError, AnalysisCancelledError, LimitExceededError, ParameterError, RunError
from corpus.io.images import IMAGE_EXTENSIONS, ImageLimits
from corpus.runs import load_run

__all__ = ["CorpusService", "ServerConfig"]

#: Longest side of the preview sent to the assistant.
PREVIEW_PX = 1024
#: Lists longer than this are cut, with the total stated, so an answer never floods the conversation.
MAX_LISTED = 25
#: Largest file served as an MCP resource. Bigger ones are read from the disk.
MAX_RESOURCE_BYTES = 10 * 1024 * 1024


@dataclass(frozen=True)
class ServerConfig:
    """Folders the server may read, the one it writes to, and its limits."""

    allowed_dirs: tuple
    output_dir: Path | None
    image_limits: ImageLimits = field(default_factory=lambda: ImageLimits(200 * 1024 * 1024, 100_000_000))
    max_images: int = 200
    max_concurrent: int = 2
    timeout_s: float = 1800

    def __post_init__(self):
        roots = tuple(Path(path).expanduser().resolve() for path in self.allowed_dirs)
        object.__setattr__(self, "allowed_dirs", roots)
        output = self.output_dir or (roots[0] / "corpus_results" if roots else None)
        object.__setattr__(self, "output_dir", Path(output).expanduser().resolve() if output else None)


class CorpusService:
    """The tools of the server as plain methods that return JSON-ready dictionaries."""

    def __init__(self, config):
        self.config = config
        self._slots = threading.BoundedSemaphore(config.max_concurrent)

    # --- access -----------------------------------------------------------

    def _inside(self, path, what):
        """Resolve ``path``, links included, and refuse it outside the allowed folders.

        The check comes before looking whether the file exists, so the answer reveals
        nothing about the rest of the disk.
        """
        roots = self.config.allowed_dirs
        if not roots:
            raise AccessDeniedError(
                "The server has no folder it may read.",
                hint="Start it with --allow-dir FOLDER, or set CORPUS_ALLOWED_DIRS in the client configuration.",
            )
        if not str(path).strip() or "\0" in str(path):
            raise ParameterError(f"The {what} path is empty or not valid.")
        path = Path(path).expanduser()
        options = [path] if path.is_absolute() else [root / path for root in roots]
        try:
            resolved = [option.resolve() for option in options]
        except (OSError, RuntimeError) as error:
            raise ParameterError(f"The {what} path is not valid.") from error
        inside = [option for option in resolved if any(option.is_relative_to(root) for root in roots)]
        if not inside:
            raise AccessDeniedError(
                f"The {what} is outside the folders this server may read.",
                hint="Move or copy the file, or ask the user to add its folder to the server configuration.",
                details={"allowed_dirs": [str(root) for root in roots]},
            )
        return next((option for option in inside if option.exists()), inside[0])

    def _file(self, path, what, extensions):
        resolved = self._inside(path, what)
        if resolved.suffix.lower() not in extensions:
            raise ParameterError(f"The {what} must be one of these types: {', '.join(extensions)}.")
        if not resolved.is_file():
            raise ParameterError(f"The {what} does not exist: {resolved}")
        return resolved

    def _image(self, path):
        return self._file(path, "image", IMAGE_EXTENSIONS)

    def _run(self, run_id):
        if self.config.output_dir is None:
            raise RunError("The server has no results folder.")
        run = load_run(run_id, self.config.output_dir)
        if not run.path.resolve().is_relative_to(self.config.output_dir):
            raise AccessDeniedError("The run is outside the results folder.")
        return run

    def _output_dir(self):
        if self.config.output_dir is None:
            self._inside(".", "output")  # explains how to configure the folders
        return self.config.output_dir

    @contextlib.contextmanager
    def _slot(self, should_cancel=None):
        """Wait for one of the places for heavy work, giving up if the call is cancelled."""
        while not self._slots.acquire(timeout=0.2):
            if should_cancel and should_cancel():
                raise AnalysisCancelledError("Cancelled while waiting for another analysis to finish.")
        try:
            yield
        finally:
            self._slots.release()

    # --- answers ----------------------------------------------------------

    @staticmethod
    def _compact(data):
        """Shorten the lists that grow with the number of images."""
        run_id = data.get("run_id")
        if "artifacts" in data:
            listed = sorted(data["artifacts"], key=lambda entry: (entry["name"].count("/"), entry["name"]))
            data["artifacts_total"] = len(listed)
            data["artifacts"] = [
                {
                    "name": entry["name"], "kind": entry["kind"], "mime_type": entry["mime_type"],
                    "bytes": entry["bytes"], "path": entry["path"], "uri": f"corpus://runs/{run_id}/{entry['name']}",
                }
                for entry in listed[:MAX_LISTED]
            ]
        for name in ("errors", "by_image"):
            if isinstance(data.get(name), list) and len(data[name]) > MAX_LISTED:
                data[f"{name}_total"] = len(data[name])
                data[name] = data[name][:MAX_LISTED]
        for warning in data.get("warnings", []):
            if isinstance(warning, dict) and len(warning["images"]) > 10:
                warning["images"] = [*warning["images"][:10], f"and {len(warning['images']) - 10} more"]
        fingerprints = data.get("provenance", {}).get("fingerprints", {})
        if len(fingerprints) > 1:
            data["provenance"]["fingerprints"] = "One per image, in its measurements.json"
        return data

    def preview(self, run_id, image_id):
        """Annotated image as base64 JPEG, reduced to :data:`PREVIEW_PX`. ``None`` if it was not saved."""
        run = self._run(run_id)
        if image_id not in {image["id"] for image in run.manifest["images"]}:
            raise ParameterError(f"There is no image {image_id!r} in this run.")
        path = run.path / image_id / "processed_image.jpg"
        picture = cv2.imread(str(path)) if path.is_file() else None
        if picture is None:
            return None
        scale = PREVIEW_PX / max(picture.shape[:2])
        if scale < 1:
            picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(data.tobytes()).decode("ascii") if ok else None

    def resource(self, run_id, name):
        """Bytes of one file listed in the manifest of a run."""
        run = self._run(run_id)
        if name not in {entry["name"] for entry in run.manifest["artifacts"]}:
            raise RunError(f"Run {run.id} has no file {name!r}.")
        path = (run.path / name).resolve()
        if not path.is_relative_to(run.path.resolve()) or not path.is_file():
            raise AccessDeniedError("The file is outside the run.")
        if path.stat().st_size > MAX_RESOURCE_BYTES:
            raise LimitExceededError(f"{name} is too large to be sent. Open it at {path}.")
        return path.read_bytes()

    # --- tools ------------------------------------------------------------

    def get_capabilities(self):
        data = api.get_capabilities()
        data["server"] = {
            "allowed_dirs": [str(root) for root in self.config.allowed_dirs],
            "output_dir": str(self.config.output_dir) if self.config.output_dir else None,
            "max_images_per_batch": self.config.max_images,
            "max_image_pixels": self.config.image_limits.max_pixels,
            "network": "Images never leave this computer. Only download_model uses the network.",
        }
        return data

    def inspect_image(self, image_path):
        return api.inspect_image(self._image(image_path), limits=self.config.image_limits)

    def detect_scale_bar(self, image_path, max_candidates=5):
        return api.detect_scale_bar(
            self._image(image_path), max_candidates=max_candidates, limits=self.config.image_limits
        )

    def analyze_image(self, image_path, *, options, formats=None, sample_id=None, should_cancel=None):
        path = self._image(image_path)
        # Checked before waiting for a place, so that a wrong option is answered at once.
        checked = api.AnalysisOptions.from_dict(options)
        with self._slot(should_cancel):
            result = api.analyze_image(
                path, output_dir=self._output_dir(), formats=formats, sample_id=sample_id, options=checked,
                limits=self.config.image_limits, allow_custom_model=False,
            )
        return self._compact(result.to_dict())

    def analyze_batch(self, *, image_paths=None, input_dir=None, manifest_path=None, options, formats=None,
                      on_progress=None, should_cancel=None):
        checked = api.AnalysisOptions.from_dict(options)
        folder = self._inside(input_dir, "input folder") if input_dir else None
        manifest = self._file(manifest_path, "manifest", (".csv",)) if manifest_path else None
        images = [self._image(path) for path in image_paths or ()]
        items = collect_items(images, folder, manifest)
        if len(items) > self.config.max_images:
            raise LimitExceededError(
                f"The batch has {len(items)} images; this server accepts {self.config.max_images}.",
                hint="Split the batch, or run it with the corpus batch command.",
            )
        # A manifest or a link inside the folder can point anywhere, so each image is checked.
        items = [BatchItem(self._inside(item.path, f"image {item.path.name}"), item.sample_id, item.changes) for item in items]
        with self._slot(should_cancel):
            result = api.analyze_batch(
                items, output_dir=self._output_dir(), formats=formats, options=checked,
                limits=self.config.image_limits, max_images=self.config.max_images, on_progress=on_progress,
                should_cancel=should_cancel, allow_custom_model=False,
            )
        return self._compact(result.to_dict())

    def count_particles(self, run_id, **criteria):
        return self._compact(api.count_particles(self._run(run_id), **criteria))

    def get_statistics(self, run_id, *, image_id=None, subset="all", group_by="run"):
        if group_by not in ("run", "image", "sample"):
            raise ParameterError("group_by must be run, image or sample.")
        data = api.get_statistics(self._run(run_id), image_id=image_id, subset=subset)
        groups = {"image": data.pop("by_image"), "sample": data.pop("by_sample")}
        if group_by != "run":
            chosen = groups[group_by]
            data["groups"] = dict(list(chosen.items())[:MAX_LISTED])
            data["groups_total"] = len(chosen)
        return data

    def get_results(self, run_id, *, image_id=None, offset=0, limit=50):
        return self._compact(api.get_results(self._run(run_id), image_id=image_id, offset=offset, limit=limit))

    def export_results(self, run_id, formats):
        with self._slot():
            return self._compact(api.export_results(self._run(run_id), formats))

    def validate_measurements(self, run_id, reference_path, reference_name="manual"):
        reference = self._file(reference_path, "reference table", (".csv",))
        with self._slot():
            return self._compact(
                api.validate_measurements(self._run(run_id), reference, reference_name=reference_name)
            )

    def list_models(self):
        return {"ok": True, "models": api.list_models(), "warnings": []}

    def download_model(self, model_id, accept_license=None):
        with self._slot():
            return {"ok": True, **api.download_model(model_id, accept_license=accept_license), "warnings": []}
