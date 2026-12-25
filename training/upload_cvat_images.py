import argparse
import json
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DEFAULT_IMAGES = ROOT / "data" / "annotations" / "label_studio_core_shell_v2_800_visual_reviewed" / "images"


def api_json(url, token=None, payload=None, method=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Token {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8", "replace")
        return json.loads(body) if body else {}


def login(base_url, username, password):
    response = api_json(
        f"{base_url}/api/auth/login",
        payload={"username": username, "password": password},
        method="POST",
    )
    token = response.get("key")
    if not token:
        raise RuntimeError("CVAT login succeeded but did not return an API token.")
    return token


def list_paginated(base_url, token, endpoint):
    url = f"{base_url}{endpoint}"
    results = []
    while url:
        page = api_json(url, token=token)
        if isinstance(page, list):
            results.extend(page)
            break
        results.extend(page.get("results", []))
        url = page.get("next")
    return results


def get_or_create_project(base_url, token, name):
    projects = list_paginated(base_url, token, "/api/projects?page_size=100")
    for project in projects:
        if project.get("name") == name:
            return project["id"], True
    payload = {
        "name": name,
        "labels": [
            {"name": "Au_core", "color": "#e53935", "attributes": []},
            {"name": "SiO2_outer", "color": "#00acc1", "attributes": []},
        ],
    }
    project = api_json(f"{base_url}/api/projects", token=token, payload=payload, method="POST")
    return project["id"], False


def get_or_create_task(base_url, token, project_id, name):
    tasks = list_paginated(base_url, token, f"/api/tasks?page_size=100&project_id={project_id}")
    for task in tasks:
        if task.get("name") == name:
            return task["id"], True
    task = api_json(
        f"{base_url}/api/tasks",
        token=token,
        payload={"name": name, "project_id": project_id},
        method="POST",
    )
    return task["id"], False


def multipart_body(fields, files):
    boundary = f"----CorpusCVAT{uuid.uuid4().hex}"
    chunks = []
    for name, value in fields.items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    for name, path in files:
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode("utf-8")
        )
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return boundary, b"".join(chunks)


def upload_images(base_url, token, task_id, image_paths):
    fields = {
        "image_quality": "70",
        "use_cache": "true",
        "sorting_method": "lexicographical",
    }
    boundary, body = multipart_body(fields, [(f"client_files[{index}]", path) for index, path in enumerate(image_paths)])
    request = urllib.request.Request(
        f"{base_url}/api/tasks/{task_id}/data",
        data=body,
        headers={
            "Authorization": f"Token {token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        text = response.read().decode("utf-8", "replace")
        try:
            return json.loads(text) if text else {}
        except json.JSONDecodeError:
            return {"response": text}


def image_paths(root):
    root = Path(root)
    paths = [path for path in sorted(root.iterdir()) if path.is_file() and path.suffix.lower() in IMAGE_EXTS]
    if not paths:
        raise FileNotFoundError(f"No images found in {root}")
    return paths


def main():
    parser = argparse.ArgumentParser(description="Create a CVAT project/task and upload local Corpus images.")
    parser.add_argument("--base-url", default=os.environ.get("CVAT_URL", "http://localhost:8080"))
    parser.add_argument("--username", default=os.environ.get("CVAT_USERNAME", "luis"))
    parser.add_argument("--password", default=os.environ.get("CVAT_PASSWORD", ""))
    parser.add_argument("--project-name", default="Corpus Au@SiO2 Core-Shell v0")
    parser.add_argument("--task-name", default="Corpus visual-reviewed 324 v0")
    parser.add_argument("--images", default=str(DEFAULT_IMAGES))
    parser.add_argument("--token", default=os.environ.get("CVAT_TOKEN", ""))
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    if args.token:
        token = args.token
    else:
        if not args.password:
            raise SystemExit("Provide --password or CVAT_PASSWORD.")
        token = login(args.base_url, args.username, args.password)

    project_id, reused_project = get_or_create_project(args.base_url, token, args.project_name)
    task_id, reused_task = get_or_create_task(args.base_url, token, project_id, args.task_name)
    paths = image_paths(args.images)
    upload_result = {} if args.skip_upload else upload_images(args.base_url, token, task_id, paths)
    print(
        json.dumps(
            {
                "ok": True,
                "base_url": args.base_url,
                "project_id": project_id,
                "project_reused": reused_project,
                "task_id": task_id,
                "task_reused": reused_task,
                "images": len(paths),
                "uploaded": not args.skip_upload,
                "upload_result": upload_result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as error:
        print(error.read().decode("utf-8", "replace"))
        raise
