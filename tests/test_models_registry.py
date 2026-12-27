"""Official models: nothing is downloaded or loaded without consent and verification."""

import dataclasses
import hashlib
import io
import json
import zipfile

import pytest

from corpus.errors import ModelError
from corpus.models import registry

WEIGHTS = b"pretend weights" * 1000
OFFICIAL = registry.MODELS["corpus-v10"]
#: The registered model, but with the hash of the stand-in used here.
INFO = dataclasses.replace(OFFICIAL, sha256=hashlib.sha256(WEIGHTS).hexdigest())
FILE_URL = "https://zenodo.org/api/records/25651702/files/corpus-yolo11s-seg-v10.zip/content"


def _package(weights=WEIGHTS, name=INFO.file_name):
    """A ZIP like the published one."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for member, data in ((name, weights), ("LICENSE", b"AGPL"), ("README.md", b"about"), ("predict.py", b"import x")):
            package.writestr(f"{INFO.package_folder}/{member}", data)
        package.writestr("../../escape.txt", b"outside")
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CORPUS_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("CORPUS_OFFLINE", raising=False)
    monkeypatch.setitem(registry.MODELS, INFO.id, INFO)
    return tmp_path / "models"


class Zenodo:
    """A fake record. Tests publish another package or change ``served`` and ``entry``."""

    def __init__(self):
        self.requests = []
        self.publish(_package())

    def publish(self, package):
        self.served = package
        self.entry = {"key": INFO.package, "size": len(package), "links": {"self": FILE_URL},
                      "checksum": f"md5:{hashlib.md5(package).hexdigest()}"}

    def open(self, url, host):
        assert host == "zenodo.org"
        self.requests.append(url)
        return io.BytesIO(json.dumps({"files": [self.entry]}).encode() if url == INFO.record_api else self.served)


@pytest.fixture
def zenodo(monkeypatch):
    fake = Zenodo()
    monkeypatch.setattr(registry, "_open", fake.open)
    return fake


def test_listing_uses_no_network(monkeypatch):
    monkeypatch.setattr(registry, "_open", lambda *_: pytest.fail("network used"))
    [model] = registry.list_models()
    assert model["installed"] is False
    assert model["license"] == "AGPL-3.0"
    assert model["classes"] == ["Au_core", "SiO2_outer"]


@pytest.mark.parametrize("answer", [None, "", "yes", "MIT"])
def test_the_licence_must_be_accepted(answer, zenodo):
    with pytest.raises(ModelError, match="AGPL-3.0"):
        registry.download_model(INFO.id, accept_license=answer)
    assert zenodo.requests == []


def test_download_verifies_and_reuses(zenodo, cache):
    first = registry.download_model(INFO.id, accept_license="AGPL-3.0")
    assert first["downloaded"] is True
    assert first["sha256"] == hashlib.sha256(WEIGHTS).hexdigest()
    assert first["verified"] is True
    receipt = json.loads((cache / INFO.id / registry.RECEIPT).read_text(encoding="utf-8"))
    assert receipt["package_checksum"] == zenodo.entry["checksum"]
    # Only the weights and their notices are unpacked: no scripts, and no paths taken from the package.
    assert {path.name for path in (cache / INFO.id).iterdir()} == {INFO.file_name, "LICENSE", "README.md", registry.RECEIPT}
    assert not list(cache.parent.rglob("escape.txt"))

    zenodo.requests.clear()
    assert registry.download_model(INFO.id, accept_license="AGPL-3.0")["downloaded"] is False
    assert zenodo.requests == []
    assert registry.resolve_model(None).id == INFO.id
    assert registry.resolve_model(INFO.id, backend="hybrid").verified is True


@pytest.mark.parametrize("alter", [lambda data: data[:-1], lambda data: data + b"x", lambda data: b"y" * len(data)])
def test_altered_download_is_discarded(alter, zenodo, cache):
    zenodo.served = alter(zenodo.served)
    with pytest.raises(ModelError, match="does not match the md5"):
        registry.download_model(INFO.id, accept_license="AGPL-3.0")
    assert list((cache / INFO.id).iterdir()) == []


@pytest.mark.parametrize(("package", "message"), [
    (_package(weights=b"other weights"), "official SHA-256"),
    (_package(name="other.pt"), "expected contents"),
    (b"not a zip", "expected contents"),
])
def test_a_valid_download_with_other_contents_is_discarded(package, message, zenodo, cache):
    zenodo.publish(package)
    with pytest.raises(ModelError, match=message):
        registry.download_model(INFO.id, accept_license="AGPL-3.0")
    assert list((cache / INFO.id).iterdir()) == []


@pytest.mark.parametrize("entry", [
    {"key": "other.zip"}, {"checksum": "none"}, {"checksum": "md5:"}, {"size": 0}, {"size": 10**12},
])
def test_unexpected_records_are_refused(entry, zenodo):
    zenodo.entry = {**zenodo.entry, **entry}
    with pytest.raises(ModelError):
        registry.download_model(INFO.id, accept_license="AGPL-3.0")


def test_a_modified_local_copy_is_not_loaded(zenodo, cache):
    registry.download_model(INFO.id, accept_license="AGPL-3.0")
    (cache / INFO.id / INFO.file_name).write_bytes(b"tampered")
    with pytest.raises(ModelError, match="will not be loaded"):
        registry.resolve_model(INFO.id)
    assert "does not match" in registry.list_models()[0]["problem"]
    assert registry.download_model(INFO.id, accept_license="AGPL-3.0")["downloaded"] is True


@pytest.mark.parametrize("url", ["http://zenodo.org/x", "https://example.com/x", "file:///etc/passwd"])
def test_only_the_official_host_over_https(url):
    with pytest.raises(ModelError, match="unexpected address"):
        registry._open(url, "zenodo.org")
    with pytest.raises(ModelError, match="unexpected address"):
        registry._SameHostRedirects("zenodo.org").redirect_request(None, None, 302, "", {}, url)


def test_downloads_can_be_turned_off(zenodo, monkeypatch):
    monkeypatch.setenv("CORPUS_OFFLINE", "1")
    with pytest.raises(ModelError, match="turned off"):
        registry.download_model(INFO.id, accept_license="AGPL-3.0")
    assert zenodo.requests == []


def test_missing_model_says_how_to_get_it():
    with pytest.raises(ModelError) as caught:
        registry.resolve_model(None)
    assert "corpus models download corpus-v10" in caught.value.hint


def test_custom_weights(tmp_path):
    path = tmp_path / "mine.pt"
    path.write_bytes(b"trained at home")
    model = registry.resolve_model(str(path))
    assert (model.id, model.verified, model.license) == (None, False, None)
    assert model.sha256 == hashlib.sha256(b"trained at home").hexdigest()
    with pytest.raises(ModelError, match="only loads registered"):
        registry.resolve_model(str(path), allow_custom=False)
    with pytest.raises(ModelError):
        registry.resolve_model("notes.txt")


def test_an_official_file_downloaded_by_hand_is_recognised(tmp_path):
    path = tmp_path / "renamed.pt"
    path.write_bytes(WEIGHTS)
    model = registry.resolve_model(str(path))
    assert (model.id, model.verified, model.license) == (INFO.id, True, "AGPL-3.0")
