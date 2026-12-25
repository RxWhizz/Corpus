"""Local page to approve or correct SAM proposals.

Writes `result.json` in Label Studio export format next to the package, so
`import_label_studio.py` reads it unchanged. Only tasks the person has decided on
are written: an unreviewed proposal never reaches the training set.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = ROOT / "data" / "annotations" / "label_studio_core_shell_v3_sam"
PAGE = Path(__file__).with_name("review_proposals.html")
CHOICES = {"core_shell_candidate", "not_core_shell", "decorated_or_other", "needs_review"}
LABELS = {"Au_core", "SiO2_outer"}
MAX_BODY = 5_000_000


def write_atomic(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    temporary.replace(path)


class ReviewStore:
    def __init__(self, package):
        self.package = Path(package)
        self.path = self.package / "result.json"
        tasks = json.loads((self.package / "tasks.json").read_text(encoding="utf-8"))
        self.tasks = {task["data"]["image_id"]: task for task in tasks}
        done = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        self.done = {task["data"]["image_id"]: task for task in done}

    def listing(self):
        items = []
        for image_id, task in self.tasks.items():
            reviewed = self.done.get(image_id)
            results = (reviewed["annotations"] if reviewed else task["predictions"])[0]["result"]
            polygons = [
                {"label": r["value"]["polygonlabels"][0], "points": r["value"]["points"]}
                for r in results
                if r["type"] == "polygonlabels" and r["value"]["polygonlabels"][0] in LABELS
            ]
            choice = next(r["value"]["choices"][0] for r in results if r["type"] == "choices")
            items.append(
                {
                    "id": image_id,
                    "file": f"{image_id}.png",
                    "source": task["data"].get("source_pdf", "").replace("\\", "/").rsplit("/", 1)[-1],
                    "choice": choice,
                    "reviewed": bool(reviewed),
                    "polygons": polygons,
                }
            )
        return items

    def save(self, payload):
        image_id, choice = payload["id"], payload["choice"]
        task = self.tasks[image_id]
        if choice not in CHOICES:
            raise ValueError(f"Unknown choice {choice!r}")
        width, height = int(payload["width"]), int(payload["height"])
        if width <= 0 or height <= 0:
            raise ValueError("Image size must be positive")
        results = [{"from_name": "image_review", "to_name": "image", "type": "choices", "value": {"choices": [choice]}}]
        for polygon in payload["polygons"]:
            points = [[float(x), float(y)] for x, y in polygon["points"]]
            if polygon["label"] not in LABELS or len(points) < 3:
                raise ValueError("Invalid polygon")
            results.append(
                {
                    "from_name": "particle_masks",
                    "to_name": "image",
                    "type": "polygonlabels",
                    "original_width": width,
                    "original_height": height,
                    "value": {"points": points, "polygonlabels": [polygon["label"]]},
                }
            )
        reviewed = {key: value for key, value in task.items() if key != "predictions"}
        reviewed["annotations"] = [{"result": results}]
        self.done[image_id] = reviewed
        write_atomic(self.path, [self.done[key] for key in self.tasks if key in self.done])
        return len(self.done)


def make_handler(store, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.reply(b"{}", status=403)
            if self.path == "/":
                return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/tasks":
                return self.reply(json.dumps(store.listing()).encode())
            name = self.path.removeprefix("/images/")
            if name.removesuffix(".png") in store.tasks:
                return self.reply((store.package / "images" / name).read_bytes(), "image/png")
            return self.reply(b"{}", status=404)

        def do_POST(self):
            # Requiring JSON and a local Host keeps other web pages from writing annotations.
            size = int(self.headers.get("Content-Length") or 0)
            local = self.headers.get("Host") in hosts and self.headers.get("Content-Type") == "application/json"
            if self.path != "/save" or not local or size > MAX_BODY:
                return self.reply(b"{}", status=403)
            try:
                count = store.save(json.loads(self.rfile.read(size)))
            except (KeyError, TypeError, ValueError) as error:
                return self.reply(json.dumps({"error": str(error)}).encode(), status=400)
            return self.reply(json.dumps({"reviewed": count}).encode())

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ReviewStore(args.package), args.port))
    print(f"Revisor en http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
