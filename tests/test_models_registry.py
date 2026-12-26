"""Official models: nothing is downloaded or loaded without consent and verification."""

import hashlib
import io
import json

import pytest

from corpus.errors import ModelError
from corpus.models import registry

WEIGHTS = b"pretend weights" * 1000
INFO = registry.MODELS["corpus-v10"]
FILE_URL = "https://zenodo.org/api/records/25651702/files/corpus_v10_best.pt/content"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CORPUS_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("CORPUS_OFFLINE", raising=False)
    # The published hash belongs to the real file, not to the stand-in used here.
    monkeypatch.setitem(registry.MODELS, INFO.id, registry.ModelInfo(**{**INFO.__dict__, "sha256": ""}))
    return tmp_path / "models"


@pytest.fixture
def zenodo(monkeypatch):
    """A fake record. Tests change ``served`` or ``entry`` to simulate problems."""

    class Zenodo:
        served = WEIGHTS
        entry = {"key": INFO.file_name, "size": len(WEIGHTS), "checksum": f"md5:{hashlib.md5(WEIGHTS).hexdigest()}",
                 "links": {"self": FILE_URL}}
        requests = []

        def open(self, url, host):
            assert host == "zenodo.org"
            self.requests.append(url)
            return io.BytesIO(json.dumps({"files": [self.entry]}).encode() if url == INFO.record_api else self.served)

    fake = Zenodo()
    fake.requests = []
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
    assert receipt["published_checksum"] == zenodo.entry["checksum"]
    assert receipt["checksum_source"] == INFO.record_api

    zenodo.requests.clear()
    assert registry.download_model(INFO.id, accept_license="AGPL-3.0")["downloaded"] is False
    assert zenodo.requests == []
    assert registry.resolve_model(None).id == INFO.id
    assert registry.resolve_model(INFO.id, backend="hybrid").verified is True


@pytest.mark.parametrize("served", [WEIGHTS[:-1], WEIGHTS + b"x", b"y" * len(WEIGHTS)])
def test_altered_download_is_discarded(served, zenodo, cache):
    zenodo.served = served
    with pytest.raises(ModelError, match="does not match"):
        registry.download_model(INFO.id, accept_license="AGPL-3.0")
    assert list((cache / INFO.id).iterdir()) == []


def test_pinned_hash_wins_over_the_record(zenodo, monkeypatch):
    monkeypatch.setitem(registry.MODELS, INFO.id, registry.ModelInfo(**{**INFO.__dict__, "sha256": "0" * 64}))
    with pytest.raises(ModelError, match="pinned"):
        registry.download_model(INFO.id, accept_license="AGPL-3.0")


@pytest.mark.parametrize("entry", [
    {"key": "other.pt"}, {"checksum": "none"}, {"checksum": "md5:"}, {"size": 0}, {"size": 10**12},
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
    path.write_bytes(WEIGHTS)
    model = registry.resolve_model(str(path))
    assert (model.verified, model.license) == (False, None)
    assert model.sha256 == hashlib.sha256(WEIGHTS).hexdigest()
    with pytest.raises(ModelError, match="only loads registered"):
        registry.resolve_model(str(path), allow_custom=False)
    with pytest.raises(ModelError):
        registry.resolve_model("notes.txt")
