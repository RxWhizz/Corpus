"""The MCP server: access rules, schemas, and a whole session over stdio."""

import base64
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
from agent_helpers import DEMO, IMAGES, ROOT, SPHERES

from corpus.errors import AccessDeniedError, CorpusError, LimitExceededError, ModelError, ParameterError, RunError
from corpus.io.images import ImageLimits
from corpus.mcp import server as server_module
from corpus.mcp.service import MAX_LISTED, CorpusService, ServerConfig

OPTIONS = {"scale_nm": 100, "scale_px": 100, "shape_preset": "spheres", "mode": "both",
           "core_radius_nm": [5, 40], "outer_radius_nm": [30, 90]}
TOOLS = {"get_capabilities", "inspect_image", "detect_scale_bar", "analyze_image", "count_particles", "analyze_batch",
         "get_statistics", "get_results", "export_results", "validate_measurements", "list_models", "download_model"}


@pytest.fixture
def workspace(tmp_path):
    """An allowed folder with one image, next to a private one."""
    allowed, private = tmp_path / "allowed", tmp_path / "private"
    allowed.mkdir()
    private.mkdir()
    shutil.copy(SPHERES, allowed / "image.png")
    shutil.copy(SPHERES, private / "secret.png")
    return allowed


@pytest.fixture
def service(workspace):
    return CorpusService(ServerConfig(allowed_dirs=(workspace,), output_dir=None))


class TestAccess:
    def test_paths_inside_are_accepted(self, service, workspace):
        for path in ("image.png", str(workspace / "image.png"), "./image.png"):
            assert service.inspect_image(path)["ok"]

    @pytest.mark.parametrize("path", [
        "../private/secret.png", "/etc/passwd", "../private/missing.png", "sub/../../private/secret.png", "~/x.png",
    ])
    def test_paths_outside_are_refused(self, path, service):
        with pytest.raises(AccessDeniedError):
            service.inspect_image(path)

    def test_a_similar_folder_name_is_still_outside(self, service, workspace):
        sibling = workspace.parent / "allowed_not"
        sibling.mkdir()
        shutil.copy(SPHERES, sibling / "image.png")
        with pytest.raises(AccessDeniedError):
            service.inspect_image(str(sibling / "image.png"))

    @pytest.mark.skipif(sys.platform == "win32", reason="creating links needs privileges on Windows")
    def test_links_to_the_outside_are_refused(self, service, workspace):
        (workspace / "link.png").symlink_to(workspace.parent / "private" / "secret.png")
        (workspace / "folder").symlink_to(workspace.parent / "private")
        with pytest.raises(AccessDeniedError):
            service.inspect_image("link.png")
        with pytest.raises(AccessDeniedError):
            service.inspect_image("folder/secret.png")
        with pytest.raises(AccessDeniedError):
            service.analyze_batch(input_dir=".", options=OPTIONS)

    def test_a_manifest_cannot_reach_outside(self, service, workspace):
        (workspace / "manifest.csv").write_text("image\n../private/secret.png\n", encoding="utf-8")
        with pytest.raises(AccessDeniedError):
            service.analyze_batch(manifest_path="manifest.csv", options=OPTIONS)
        assert not (workspace / "corpus_results").exists()

    @pytest.mark.parametrize("path", ["", " ", "a\0b.png"])
    def test_malformed_paths(self, path, service):
        with pytest.raises(ParameterError):
            service.inspect_image(path)

    def test_other_types_are_refused(self, service, workspace):
        (workspace / "script.py").write_text("print(1)")
        with pytest.raises(ParameterError, match="one of these types"):
            service.inspect_image("script.py")

    def test_limits(self, workspace):
        small = CorpusService(ServerConfig((workspace,), None, image_limits=ImageLimits(max_pixels=1000)))
        with pytest.raises(LimitExceededError):
            small.analyze_image("image.png", options=OPTIONS)
        shutil.copy(SPHERES, workspace / "second.png")
        single = CorpusService(ServerConfig((workspace,), None, max_images=1))
        with pytest.raises(LimitExceededError):
            single.analyze_batch(input_dir=".", options=OPTIONS)

    def test_without_folders_nothing_is_readable(self):
        with pytest.raises(AccessDeniedError, match="no folder"):
            CorpusService(ServerConfig((), None)).inspect_image(str(SPHERES))

    def test_custom_weights_are_refused(self, service, workspace):
        (workspace / "mine.pt").write_bytes(b"x")
        with pytest.raises(ModelError, match="registered"):
            service.analyze_image("image.png", options={**OPTIONS, "backend": "ai", "model": str(workspace / "mine.pt")})

    def test_runs_and_files_stay_in_the_results_folder(self, service):
        run_id = service.analyze_image("image.png", options=OPTIONS)["run_id"]
        for wrong in ("..", "../allowed", "/etc", "20260101T000000Z_00000000"):
            with pytest.raises(RunError):
                service.get_results(wrong)
        for wrong in ("../../image.png", "/etc/passwd", "manifest.json", "image_001/nothing.json"):
            with pytest.raises(CorpusError):
                service.resource(run_id, wrong)
        assert service.resource(run_id, "summary.json").startswith(b"{")

    def test_a_forged_manifest_cannot_expose_other_files(self, service, workspace):
        answer = service.analyze_image("image.png", options=OPTIONS)
        path = workspace / "corpus_results" / f"run_{answer['run_id']}" / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["artifacts"].append({**manifest["artifacts"][0], "name": "../../../private/secret.png"})
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(AccessDeniedError):
            service.resource(answer["run_id"], "../../../private/secret.png")


class TestAnswers:
    def test_long_lists_are_cut(self, service, workspace):
        image = cv2.imread(str(SPHERES))
        for index in range(MAX_LISTED + 5):
            image[0, 0] = index  # different content, or they would be skipped as duplicates
            cv2.imwrite(str(workspace / f"copy_{index:02d}.png"), image)
        answer = service.analyze_batch(input_dir=".", options=OPTIONS, formats=["csv"])
        assert answer["images"]["analysed"] == MAX_LISTED + 6
        assert len(answer["artifacts"]) == MAX_LISTED < answer["artifacts_total"]
        assert answer["artifacts"][0]["name"] == "measurements.csv"
        assert len(json.dumps(answer)) < 20_000
        assert service.count_particles(answer["run_id"])["by_image_total"] == MAX_LISTED + 6
        assert len(json.dumps(service.get_statistics(answer["run_id"], group_by="image"))) < 60_000

    def test_the_preview_is_reduced(self, service, workspace):
        large = cv2.resize(cv2.imread(str(SPHERES)), (3000, 3000))
        cv2.imwrite(str(workspace / "large.png"), large)
        run_id = service.analyze_image("large.png", options={"scale_nm": 100, "scale_px": 586})["run_id"]
        picture = cv2.imdecode(np.frombuffer(base64.b64decode(service.preview(run_id, "image_001")), np.uint8), 1)
        assert max(picture.shape) == 1024
        with pytest.raises(ParameterError):
            service.preview(run_id, "../image_001")


class TestStartup:
    def test_home_and_root_are_not_shared_by_default(self, monkeypatch, tmp_path):
        monkeypatch.delenv("CORPUS_ALLOWED_DIRS", raising=False)
        monkeypatch.setattr(server_module.Path, "home", lambda: tmp_path)
        monkeypatch.chdir(tmp_path)
        assert server_module._default_dirs() == []
        (tmp_path / "project").mkdir()
        monkeypatch.chdir(tmp_path / "project")
        assert server_module._default_dirs() == [(tmp_path / "project").resolve()]
        monkeypatch.setenv("CORPUS_ALLOWED_DIRS", os.pathsep.join(["/a", "/b"]))
        assert server_module._default_dirs() == ["/a", "/b"]

    def test_check_shows_the_configuration(self, tmp_path, capsys):
        assert server_module.main(["--allow-dir", str(tmp_path), "--check"]) == 0
        shown = json.loads(capsys.readouterr().out)
        assert shown["allowed_dirs"] == [str(tmp_path.resolve())]

    def test_without_the_package_it_says_what_to_install(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "mcp.server", None)
        assert server_module.main(["--allow-dir", str(tmp_path)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "corpus-tem[mcp]" in captured.err


# --- protocol: everything below needs the mcp package --------------------------


@pytest.fixture
def mcp():
    return pytest.importorskip("mcp", reason="the mcp extra is not installed")


def _session(mcp, scenario, *arguments):
    """Run ``scenario(client)`` against a real ``corpus-mcp`` process."""
    import anyio

    async def connect():
        parameters = mcp.StdioServerParameters(
            command=sys.executable, args=["-m", "corpus.mcp.server", *map(str, arguments)], cwd=str(ROOT),
        )
        async with mcp.Client(mcp.stdio_client(parameters)) as client:
            return await scenario(client)

    return anyio.run(connect)


def test_complete_workflow_over_stdio(mcp, tmp_path):
    """What an assistant does, from the image to the files, with no window and no network."""

    async def scenario(client):
        async def call(name, **arguments):
            result = await client.call_tool(name, arguments)
            assert json.loads(result.content[0].text) == result.structured_content
            return result

        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        assert set(listed) == TOOLS
        for tool in listed.values():
            assert tool.description
            assert tool.input_schema["additionalProperties"] is False
            assert {"ok", "warnings", "artifacts"} <= set(tool.output_schema["properties"])
        assert listed["analyze_image"].input_schema["required"] == ["image_path"]
        assert listed["download_model"].annotations.open_world_hint is True
        assert all(not listed[name].annotations.open_world_hint for name in TOOLS - {"download_model"})

        assert (await call("inspect_image", image_path=SPHERES.name)).structured_content["width"] == 512

        refused = await call("analyze_image", image_path=SPHERES.name)
        assert refused.is_error
        assert refused.structured_content["error"]["code"] == "calibration_required"

        bar = (await call("detect_scale_bar", image_path=SPHERES.name)).structured_content["candidates"][0]
        analysed = await call("analyze_image", image_path=SPHERES.name, **{**OPTIONS, "scale_px": bar["width_px"]})
        data = analysed.structured_content
        assert (data["particle_count"], data["calibration_verified"]) == (4, False)
        assert [block.type for block in analysed.content] == ["text", "image"]

        run_id = data["run_id"]
        assert (await call("count_particles", run_id=run_id)).structured_content["particle_count"] == 4
        pooled = (await call("get_statistics", run_id=run_id)).structured_content["pooled"]
        assert pooled["shell_thickness"]["mean"] == pytest.approx(32.75)
        exported = (await call("export_results", run_id=run_id, formats=["coco", "figures", "zip"])).structured_content
        assert {entry["kind"] for entry in exported["artifacts"]} == {"coco_segmentation", "figure", "package"}
        for entry in exported["artifacts"] + data["artifacts"]:
            assert os.path.isfile(entry["path"])

        table = (await client.read_resource(f"corpus://runs/{run_id}/measurements.csv")).contents[0]
        assert table.text.count("\n") == 5
        mask = (await client.read_resource(f"corpus://runs/{run_id}/image_001/masks/core_mask.png")).contents[0]
        assert mask.mime_type == "image/png"
        assert base64.b64decode(mask.blob).startswith(b"\x89PNG")
        with pytest.raises(mcp.MCPError):
            await client.read_resource(f"corpus://runs/{run_id}/%2E%2E/%2E%2E/x.json")

        wrong = await client.call_tool("analyze_image", {"image_path": SPHERES.name, "core_radius": [5, 40]})
        assert wrong.is_error  # a misspelt limit must not be ignored
        outside = await call("inspect_image", image_path="/etc/passwd")
        assert outside.structured_content["error"]["code"] == "access_denied"
        licence = await call("download_model", model_id="corpus-v10")
        assert licence.is_error
        assert licence.structured_content["error"]["details"]["license"] == "AGPL-3.0"
        return True

    assert _session(mcp, scenario, "--allow-dir", IMAGES, "--output-dir", tmp_path)


def test_batches_report_progress_and_run_in_parallel(mcp, tmp_path):
    import anyio

    async def scenario(client):
        steps, answers = [], []

        async def progress(done, total, message):
            steps.append((done, total))

        async def analyse(callback=None):
            result = await client.call_tool("analyze_batch", {"input_dir": "images", **OPTIONS}, progress_callback=callback)
            answers.append(result.structured_content)

        async with anyio.create_task_group() as group:
            group.start_soon(analyse, progress)
            group.start_soon(analyse)
            group.start_soon(analyse)
        assert len({answer["run_id"] for answer in answers}) == 3
        assert len({json.dumps(answer["statistics"]) for answer in answers}) == 1
        assert steps[0] == (0, 6)
        return True

    assert _session(mcp, scenario, "--allow-dir", DEMO, "--output-dir", tmp_path)


def test_a_call_over_the_time_limit_is_stopped(mcp, tmp_path):
    async def scenario(client):
        result = await client.call_tool("analyze_batch", {"input_dir": "images", **OPTIONS})
        return result.structured_content

    answer = _session(mcp, scenario, "--allow-dir", DEMO, "--output-dir", tmp_path, "--timeout", "0.02")
    assert answer["error"]["code"] == "limit_exceeded"


def test_stdout_carries_only_the_protocol(mcp, tmp_path):
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}
    done = subprocess.run(
        [sys.executable, "-m", "corpus", "mcp", "--allow-dir", str(tmp_path)], cwd=ROOT,
        input=json.dumps(request) + "\n", capture_output=True, text=True, timeout=60,
    )
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert lines[0]["result"]["serverInfo"]["name"] == "corpus"
    assert "never invent" in lines[0]["result"]["instructions"]
