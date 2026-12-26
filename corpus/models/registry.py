"""Which models are official, where they come from and whether a copy can be trusted.

Loading a ``.pt`` file can run code stored in it, so integrity is a safety matter and
not only a scientific one. A registered model is used only when its SHA-256 matches the
one recorded when it was downloaded, and the download itself is checked against the
checksum that Zenodo publishes for the record.
"""

import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from corpus import __version__
from corpus.errors import ModelError
from corpus.io.provenance import file_sha256

__all__ = [
    "MODELS", "ModelInfo", "ResolvedModel", "cache_dir", "download_model", "get_model_info", "list_models",
    "resolve_model",
]

_TIMEOUT_S = 60
#: Upper bound for a download, far above the size of the published weights.
MAX_MODEL_BYTES = 500 * 1024 * 1024
RECEIPT = "verification.json"


@dataclass(frozen=True)
class ModelInfo:
    """One published model. ``sha256`` is filled in when the hash is pinned in Corpus itself."""

    id: str
    name: str
    version: str
    file_name: str
    doi: str
    record_api: str
    license: str
    license_note: str
    architecture: str
    classes: tuple
    backends: tuple
    requires: str
    intended_use: str
    limitations: str
    dataset_doi: str
    sha256: str = ""


MODELS = {
    "corpus-v10": ModelInfo(
        id="corpus-v10",
        name="Corpus v10",
        version="10",
        file_name="corpus_v10_best.pt",
        doi="10.5281/zenodo.25651702",
        record_api="https://zenodo.org/api/records/25651702",
        license="AGPL-3.0",
        license_note="Separate from Corpus, which is MIT. Ultralytics, needed to run it, is also AGPL-3.0.",
        architecture="YOLO11s-seg",
        classes=("Au_core", "SiO2_outer"),
        backends=("ai", "hybrid"),
        requires="ultralytics>=8.3",
        intended_use="Proposals of cores and outer contours in TEM images of core-shell nanoparticles, for review.",
        limitations=(
            "Evaluated in pixels against model-assisted labels reviewed by one person. This does not establish "
            "accuracy in nanometres, nor on other materials or imaging modes."
        ),
        dataset_doi="10.5281/zenodo.25651650",
    ),
}


@dataclass(frozen=True)
class ResolvedModel:
    """A weights file ready to load. ``verified`` is true only for registered models."""

    path: str
    sha256: str
    id: str | None = None
    license: str | None = None
    doi: str | None = None
    verified: bool = False

    def to_record(self):
        """For the provenance of a run: no local folders, only the file name."""
        return {
            "id": self.id,
            "file_name": Path(self.path).name,
            "sha256": self.sha256,
            "license": self.license,
            "doi": self.doi,
            "verified": self.verified,
        }


def cache_dir():
    """Folder of the downloaded models: ``CORPUS_MODEL_DIR`` or the user's cache folder."""
    if os.environ.get("CORPUS_MODEL_DIR"):
        return Path(os.environ["CORPUS_MODEL_DIR"]).expanduser()
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "corpus" / "models"


def get_model_info(model_id):
    try:
        return MODELS[model_id]
    except KeyError:
        raise ModelError(
            f"Unknown model: {model_id!r}.", hint=f"Registered models: {', '.join(sorted(MODELS))}."
        ) from None


def _installed(info):
    """The verified local copy of ``info``, ``None`` if it was never downloaded; error if altered."""
    folder = cache_dir() / info.id
    weights, receipt = folder / info.file_name, folder / RECEIPT
    if not weights.is_file() or not receipt.is_file():
        return None
    try:
        expected = info.sha256 or json.loads(receipt.read_text(encoding="utf-8"))["sha256"]
    except (ValueError, KeyError, TypeError) as error:
        raise ModelError(
            f"The verification record of {info.id} is damaged.", hint="Download the model again."
        ) from error
    digest = file_sha256(weights)
    if digest != expected:
        raise ModelError(
            f"The local copy of {info.id} does not match the verified checksum and will not be loaded.",
            hint="Download the model again.",
            details={"expected_sha256": expected, "actual_sha256": digest},
        )
    return ResolvedModel(str(weights), digest, info.id, info.license, info.doi, verified=True)


def ai_runtime_available():
    """Whether Ultralytics is installed. Does not import it."""
    return importlib.util.find_spec("ultralytics") is not None


def list_models():
    """Every registered model with its licence, use, and state on this computer."""
    listed = []
    for info in MODELS.values():
        entry = {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(info).items()}
        entry.pop("record_api")
        entry["url"] = f"https://doi.org/{info.doi}"
        try:
            local = _installed(info)
            entry.update(installed=local is not None, sha256=local.sha256 if local else info.sha256 or None)
        except ModelError as error:
            entry.update(installed=False, problem=str(error))
        entry["runtime_available"] = ai_runtime_available()
        listed.append(entry)
    return listed


def resolve_model(model, *, backend="ai", allow_custom=True):
    """Find the weights for ``model``: a registered id, a path to a ``.pt`` file, or ``None``.

    With ``None`` the only candidate is a registered model that supports ``backend``
    and that somebody already downloaded. Nothing is ever downloaded here.
    """
    if model is None:
        candidates = [info for info in MODELS.values() if backend in info.backends]
        for info in candidates:
            local = _installed(info)
            if local:
                return local
        raise ModelError(
            f"The {backend} method needs a model and none is installed.",
            hint=(
                f"With the user's permission, download {candidates[0].id} "
                f"(licence {candidates[0].license}): corpus models download {candidates[0].id} "
                f"--accept-license {candidates[0].license}. The classical method needs no model."
            ),
        )
    if model in MODELS:
        info = MODELS[model]
        if backend not in info.backends:
            raise ModelError(f"{model} does not support the {backend} method.")
        local = _installed(info)
        if local is None:
            raise ModelError(
                f"{model} is not downloaded.",
                hint=f"corpus models download {model} --accept-license {info.license}",
            )
        return local
    if not allow_custom:
        raise ModelError(
            f"{model!r} is not a registered model, and this server only loads registered ones.",
            hint=f"Registered models: {', '.join(sorted(MODELS))}.",
        )
    path = Path(model).expanduser()
    if path.suffix.lower() != ".pt":
        raise ModelError(f"{model!r} is neither a registered model nor a .pt file.")
    if not path.is_file():
        raise ModelError(f"Model weights not found: {path}")
    return ResolvedModel(str(path.resolve()), file_sha256(path))


# --- download ----------------------------------------------------------------


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects only within the host that publishes the record, over HTTPS."""

    def __init__(self, host):
        self.host = host

    def redirect_request(self, request, response, code, message, headers, new_url):
        target = urllib.parse.urlsplit(new_url)
        if target.scheme != "https" or target.hostname != self.host:
            raise ModelError(f"The download was redirected to an unexpected address: {target.hostname}.")
        return super().redirect_request(request, response, code, message, headers, new_url)


def _open(url, host):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.hostname != host:
        raise ModelError(f"Refusing to download from an unexpected address: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": f"corpus-tem/{__version__}"})
    try:
        return urllib.request.build_opener(_SameHostRedirects(host)).open(request, timeout=_TIMEOUT_S)
    except (urllib.error.URLError, OSError) as error:
        raise ModelError(
            f"Could not reach {host}: {error}",
            hint="Check the network connection, or download the file from its DOI and pass its path as the model.",
        ) from error


def _published_file(info, host):
    """``(url, size, algorithm, digest)`` of the weights, as stated by the official record."""
    with _open(info.record_api, host) as response:
        try:
            record = json.loads(response.read(5_000_000))
            files = {entry["key"]: entry for entry in record["files"]}
            entry = files[info.file_name]
            algorithm, _, digest = entry["checksum"].partition(":")
            result = entry["links"]["self"], int(entry["size"]), algorithm, digest.lower()
        except (ValueError, KeyError, TypeError) as error:
            raise ModelError(f"The record {info.doi} does not list {info.file_name} as expected.") from error
    if algorithm not in hashlib.algorithms_guaranteed or not digest:
        raise ModelError(f"The record {info.doi} has no usable checksum for {info.file_name}.")
    if not 0 < result[1] <= MAX_MODEL_BYTES:
        raise ModelError(f"Unexpected size of {info.file_name}: {result[1]} bytes.")
    return result


def download_model(model_id, *, accept_license=None, force=False):
    """Download a registered model into the cache and verify it.

    ``accept_license`` must repeat the licence of the model. It is how the person
    says yes both to the download and to its terms.
    """
    info = get_model_info(model_id)
    if accept_license != info.license:
        raise ModelError(
            f"{info.name} is licensed under {info.license} and is only downloaded after accepting it.",
            hint=f"Ask the user, then repeat with accept_license={info.license!r}. {info.license_note}",
            details={"license": info.license, "doi": info.doi, "url": f"https://doi.org/{info.doi}"},
        )
    if not force:
        with contextlib.suppress(ModelError):  # an altered copy is simply replaced
            local = _installed(info)
            if local:
                return {**local.to_record(), "path": local.path, "downloaded": False}

    if os.environ.get("CORPUS_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        raise ModelError("Downloads are turned off by CORPUS_OFFLINE.")

    host = urllib.parse.urlsplit(info.record_api).hostname
    url, size, algorithm, expected = _published_file(info, host)
    folder = cache_dir() / info.id
    folder.mkdir(parents=True, exist_ok=True)
    published, sha256 = hashlib.new(algorithm), hashlib.sha256()
    handle, temporary = tempfile.mkstemp(dir=folder, suffix=".part")
    try:
        received = 0
        with os.fdopen(handle, "wb") as target, _open(url, host) as response:
            while chunk := response.read(1 << 20):
                received += len(chunk)
                if received > size:
                    break
                target.write(chunk)
                published.update(chunk)
                sha256.update(chunk)
        if received != size or published.hexdigest() != expected:
            raise ModelError(f"The downloaded file does not match the {algorithm} published in {info.doi}. Discarded.")
        if info.sha256 and sha256.hexdigest() != info.sha256:
            raise ModelError(f"The downloaded file does not match the SHA-256 pinned in Corpus for {info.id}. Discarded.")
        receipt = {
            "model_id": info.id,
            "doi": info.doi,
            "file_name": info.file_name,
            "size": size,
            "sha256": sha256.hexdigest(),
            "published_checksum": f"{algorithm}:{expected}",
            "checksum_source": info.record_api,
            "license": info.license,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        os.replace(temporary, folder / info.file_name)
        (folder / RECEIPT).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    except (OSError, urllib.error.URLError) as error:
        raise ModelError(f"The download of {info.id} failed: {error}") from error
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
    local = _installed(info)
    return {**local.to_record(), "path": local.path, "downloaded": True, "published_checksum": receipt["published_checksum"]}
