"""Local web app to review, draw, calibrate, and assist Au@SiO2 polygons.

Writes `result.json` in Label Studio export format next to the package, so
`import_label_studio.py` reads it unchanged. Only tasks the person has decided on
are written: an unreviewed proposal never reaches the training set.

Optional live computer-assisted endpoints:
- `POST /assist/yolo`: propose/re-propose `Au_core` and `SiO2_outer` with YOLO-seg + `clean_instance_mask`
- `POST /assist/sam`: interactive click/box segmentation with SAM + `clean_instance_mask`
- `POST /clean`: apply `clean_instance_mask` to a single selected polygon
- `POST /scale`: persist 2-point scale bar calibration (`nm_per_px`) into `scales.csv` and `result.json`
- `--blind`: pure manual mode (hides prior predictions and records `annotation_origin=manual_from_scratch`)
"""

import argparse
import csv
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.segmentation import DEFAULT_OPENING_FRACTION, YOLOSegBackend, clean_instance_mask  # noqa: E402

DEFAULT_PACKAGE = ROOT / "data" / "annotations" / "label_studio_core_shell_v3_sam"
DEFAULT_EMBEDDINGS = ROOT / "data" / "interim" / "sam_embeddings"
PAGE = Path(__file__).with_name("review_proposals.html")
CHOICES = {"core_shell_candidate", "not_core_shell", "decorated_or_other", "needs_review"}
LABELS = {"Au_core", "SiO2_outer"}
MAX_BODY = 5_000_000
SCALE_FIELDS = ["image_id", "scale_nm", "scale_px", "nm_per_px", "x1", "y1", "x2", "y2"]


def write_atomic(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    temporary.replace(path)


def _write_scales_csv(path, scales):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCALE_FIELDS)
        writer.writeheader()
        for image_id in sorted(scales):
            row = scales[image_id]
            line = row.get("line") or [0, 0, 0, 0]
            writer.writerow(
                {
                    "image_id": image_id,
                    "scale_nm": f"{float(row['scale_nm']):g}",
                    "scale_px": f"{float(row['scale_px']):.4f}",
                    "nm_per_px": f"{float(row['nm_per_px']):.8g}",
                    "x1": f"{float(line[0]):.3f}",
                    "y1": f"{float(line[1]):.3f}",
                    "x2": f"{float(line[2]):.3f}",
                    "y2": f"{float(line[3]):.3f}",
                }
            )
    temporary.replace(path)


def _read_scales_csv(path):
    if not path.exists():
        return {}
    scales = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image_id = (row.get("image_id") or "").strip()
            if not image_id:
                continue
            try:
                scales[image_id] = {
                    "scale_nm": float(row["scale_nm"]),
                    "scale_px": float(row["scale_px"]),
                    "nm_per_px": float(row["nm_per_px"]),
                    "line": [
                        float(row.get("x1") or 0),
                        float(row.get("y1") or 0),
                        float(row.get("x2") or 0),
                        float(row.get("y2") or 0),
                    ],
                }
            except (KeyError, ValueError):
                continue
    return scales


def _mask_to_percent_points(mask, width, height, epsilon_ratio=0.004):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(contour, epsilon_ratio * cv2.arcLength(contour, True), True).reshape(-1, 2)
    if len(approx) < 3:
        approx = contour.reshape(-1, 2)
    if len(approx) < 3:
        return None
    return [
        [round(100.0 * float(x) / width, 4), round(100.0 * float(y) / height, 4)]
        for x, y in approx
    ]


class ReviewStore:
    def __init__(
        self,
        package,
        blind=False,
        yolo_weights="",
        sam_weights="",
        embeddings_dir=DEFAULT_EMBEDDINGS,
        yolo_backend=None,
        sam_predictor=None,
    ):
        self.package = Path(package)
        self.path = self.package / "result.json"
        self.scales_path = self.package / "scales.csv"
        self.blind = bool(blind)
        self.yolo_weights = str(yolo_weights or "")
        self.sam_weights = str(sam_weights or "")
        self.embeddings_dir = Path(embeddings_dir) if embeddings_dir else None
        self._yolo_backend = yolo_backend
        self._sam_predictor = sam_predictor

        tasks = json.loads((self.package / "tasks.json").read_text(encoding="utf-8"))
        self.tasks = {task["data"]["image_id"]: task for task in tasks}
        done = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        self.done = {task["data"]["image_id"]: task for task in done}
        self.scales = _read_scales_csv(self.scales_path)
        for image_id, task in self.done.items():
            meta = task.get("meta") or {}
            if image_id not in self.scales and meta.get("nm_per_px"):
                self.scales[image_id] = {
                    "scale_nm": float(meta.get("scale_nm") or 0),
                    "scale_px": float(meta.get("scale_px") or 0),
                    "nm_per_px": float(meta["nm_per_px"]),
                    "line": meta.get("scale_line") or [0, 0, 0, 0],
                }

    def capabilities(self):
        return {
            "blind": self.blind,
            "yolo_enabled": (not self.blind) and bool(self._yolo_backend is not None or self.yolo_weights),
            "sam_enabled": (not self.blind) and bool(self._sam_predictor is not None or self.sam_weights),
        }

    def _image_path(self, image_id):
        return self.package / "images" / f"{image_id}.png"

    def _read_image(self, image_id):
        path = self._image_path(image_id)
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read image {path}")
        return frame

    def listing(self):
        items = []
        for image_id, task in self.tasks.items():
            reviewed = self.done.get(image_id)
            if reviewed:
                results = reviewed["annotations"][0]["result"]
            elif self.blind:
                results = [{"type": "choices", "value": {"choices": ["needs_review"]}}]
            else:
                predictions = task.get("predictions") or []
                results = predictions[0]["result"] if predictions else [{"type": "choices", "value": {"choices": ["needs_review"]}}]
            polygons = [
                {"label": r["value"]["polygonlabels"][0], "points": r["value"]["points"]}
                for r in results
                if r["type"] == "polygonlabels" and r["value"]["polygonlabels"][0] in LABELS
            ]
            choice = next((r["value"]["choices"][0] for r in results if r["type"] == "choices"), "needs_review")
            items.append(
                {
                    "id": image_id,
                    "file": f"{image_id}.png",
                    "source": task["data"].get("source_pdf", "").replace("\\", "/").rsplit("/", 1)[-1],
                    "choice": choice,
                    "reviewed": bool(reviewed),
                    "polygons": polygons,
                    "scale": self.scales.get(image_id),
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
        meta = dict(reviewed.get("meta") or {})
        meta["annotation_origin"] = "manual_from_scratch" if self.blind else "assisted_reviewed"
        meta["reviewed_by"] = "human"
        scale = payload.get("scale") or self.scales.get(image_id)
        if scale and float(scale.get("nm_per_px") or 0) > 0:
            meta["nm_per_px"] = float(scale["nm_per_px"])
            meta["scale_nm"] = float(scale.get("scale_nm") or 0)
            meta["scale_px"] = float(scale.get("scale_px") or 0)
            if scale.get("line"):
                meta["scale_line"] = [float(v) for v in scale["line"][:4]]
        reviewed["meta"] = meta
        reviewed["annotations"] = [{"result": results}]
        self.done[image_id] = reviewed
        write_atomic(self.path, [self.done[key] for key in self.tasks if key in self.done])
        return len(self.done)

    def save_scale(self, payload):
        image_id = payload["id"]
        if image_id not in self.tasks:
            raise KeyError(image_id)
        scale_nm = float(payload["scale_nm"])
        scale_px = float(payload["scale_px"])
        if scale_nm <= 0 or scale_px <= 0:
            raise ValueError("scale_nm and scale_px must be positive.")
        nm_per_px = scale_nm / scale_px
        line = [float(v) for v in (payload.get("line") or [0, 0, 0, 0])[:4]]
        entry = {
            "scale_nm": scale_nm,
            "scale_px": scale_px,
            "nm_per_px": nm_per_px,
            "line": line,
        }
        self.scales[image_id] = entry
        _write_scales_csv(self.scales_path, self.scales)
        if image_id in self.done:
            meta = dict(self.done[image_id].get("meta") or {})
            meta.update(
                {
                    "nm_per_px": nm_per_px,
                    "scale_nm": scale_nm,
                    "scale_px": scale_px,
                    "scale_line": line,
                }
            )
            self.done[image_id]["meta"] = meta
            write_atomic(self.path, [self.done[key] for key in self.tasks if key in self.done])
        return entry

    def clean_polygon(self, payload):
        image_id = payload["id"]
        if image_id not in self.tasks:
            raise KeyError(image_id)
        width, height = int(payload["width"]), int(payload["height"])
        if width <= 0 or height <= 0:
            raise ValueError("Image size must be positive")
        opening = float(payload.get("opening_fraction", DEFAULT_OPENING_FRACTION))
        points = [[float(x), float(y)] for x, y in payload["points"]]
        if len(points) < 3:
            raise ValueError("Polygon needs at least 3 points")
        pixel_pts = np.round([[x * width / 100.0, y * height / 100.0] for x, y in points]).astype(np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [pixel_pts], 1)
        cleaned = clean_instance_mask(mask > 0, opening_fraction=opening)
        new_points = _mask_to_percent_points(cleaned, width, height)
        if not new_points:
            raise ValueError("Cleaned mask is empty")
        return {"points": new_points}

    def assist_yolo(self, payload):
        if self.blind:
            raise PermissionError("AI assistance is disabled in --blind manual mode.")
        image_id = payload["id"]
        if image_id not in self.tasks:
            raise KeyError(image_id)
        if self._yolo_backend is None:
            if not self.yolo_weights:
                raise ValueError("No --yolo-weights configured on the review server.")
            self._yolo_backend = YOLOSegBackend(model_path=self.yolo_weights, apply_cleanup=True, auto_imgsz=True)
        frame = self._read_image(image_id)
        height, width = frame.shape[:2]
        conf = float(payload.get("confidence", 0.25))
        apply_cleanup = bool(payload.get("apply_cleanup", True))
        result = self._yolo_backend.predict(frame, confidence_threshold=conf, apply_cleanup=apply_cleanup)
        polygons = []
        classes = result.classes or ["particle"] * len(result.contours)
        for contour, label in zip(result.contours, classes, strict=True):
            if label not in LABELS:
                continue
            pts = _mask_to_percent_points(
                cv2.drawContours(np.zeros((height, width), dtype=np.uint8), [contour], -1, 1, thickness=-1) > 0,
                width,
                height,
            )
            if pts:
                polygons.append({"label": label, "points": pts})
        return {"polygons": polygons, "model_version": result.model_version, "imgsz": result.metadata.get("imgsz")}

    def assist_sam(self, payload):
        if self.blind:
            raise PermissionError("SAM assistance is disabled in --blind manual mode.")
        image_id = payload["id"]
        if image_id not in self.tasks:
            raise KeyError(image_id)
        label = payload.get("label", "Au_core")
        if label not in LABELS:
            raise ValueError(f"Unsupported label {label!r}")
        if self._sam_predictor is None:
            if not self.sam_weights:
                raise ValueError("No --sam-weights configured on the review server.")
            from propose_masks_sam import load_sam

            self._sam_predictor = load_sam(self.sam_weights, threads=3)

        frame = self._read_image(image_id)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        cache_path = (self.embeddings_dir / f"{image_id}.npy") if self.embeddings_dir else None
        if hasattr(self._sam_predictor, "set_image"):
            try:
                from propose_masks_sam import encode

                encode(self._sam_predictor, rgb, cache_path)
            except Exception:
                self._sam_predictor.set_image(rgb)

        point = payload.get("point")
        box = payload.get("box")
        if box is not None:
            x1, y1, x2, y2 = [float(v) for v in box]
            bx0, by0, bx1, by1 = min(x1, x2) * width / 100.0, min(y1, y2) * height / 100.0, max(x1, x2) * width / 100.0, max(y1, y2) * height / 100.0
            box_px = np.array([bx0, by0, bx1, by1], dtype=float)
            masks, scores, _ = self._sam_predictor.predict(box=box_px, multimask_output=True)
            ref = np.zeros((height, width), np.uint8)
            cv2.ellipse(ref, (((bx0 + bx1) / 2.0, (by0 + by1) / 2.0), (max(2.0, bx1 - bx0), max(2.0, by1 - by0)), 0), 1, -1)
            ref_bool = ref.astype(bool)
            overlaps = [( (m > 0) & ref_bool ).sum() / max(1, ( (m > 0) | ref_bool ).sum()) for m in masks]
            best_idx = int(np.argmax(overlaps))
        elif point is not None:
            px_coord = np.array([[float(point[0]) * width / 100.0, float(point[1]) * height / 100.0]], dtype=float)
            masks, scores, _ = self._sam_predictor.predict(
                point_coords=px_coord,
                point_labels=np.array([1], dtype=np.int32),
                multimask_output=True,
            )
            # Avoid grabbing the whole background: prefer the smallest valid mask for Au_core
            # and medium-sized mask for SiO2_outer among high-scoring SAM proposals.
            areas = [int((m > 0).sum()) for m in masks]
            order = sorted(range(len(masks)), key=lambda idx: areas[idx])
            best_idx = order[0] if label == "Au_core" else order[min(1, len(order) - 1)]
        else:
            raise ValueError("Provide either 'point' or 'box' for SAM assistance.")

        mask = masks[best_idx] > 0
        if bool(payload.get("apply_cleanup", True)):
            mask = clean_instance_mask(mask, opening_fraction=float(payload.get("opening_fraction", DEFAULT_OPENING_FRACTION)))
        pts = _mask_to_percent_points(mask, width, height)
        if not pts:
            raise ValueError("SAM did not produce a valid polygon.")
        return {"polygon": {"label": label, "points": pts}, "score": round(float(scores[best_idx]), 3)}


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
            if self.path == "/config":
                return self.reply(json.dumps(store.capabilities()).encode())
            name = self.path.removeprefix("/images/")
            if name.removesuffix(".png") in store.tasks:
                return self.reply((store.package / "images" / name).read_bytes(), "image/png")
            return self.reply(b"{}", status=404)

        def do_POST(self):
            # Requiring JSON and a local Host keeps other web pages from writing annotations.
            size = int(self.headers.get("Content-Length") or 0)
            local = self.headers.get("Host") in hosts and self.headers.get("Content-Type") == "application/json"
            allowed_paths = {"/save", "/clean", "/scale", "/assist/yolo", "/assist/sam"}
            if self.path not in allowed_paths or not local or size > MAX_BODY:
                return self.reply(b"{}", status=403)
            try:
                body = json.loads(self.rfile.read(size))
                if self.path == "/save":
                    return self.reply(json.dumps({"reviewed": store.save(body)}).encode())
                if self.path == "/clean":
                    return self.reply(json.dumps(store.clean_polygon(body)).encode())
                if self.path == "/scale":
                    return self.reply(json.dumps({"scale": store.save_scale(body)}).encode())
                if self.path == "/assist/yolo":
                    return self.reply(json.dumps(store.assist_yolo(body)).encode())
                if self.path == "/assist/sam":
                    return self.reply(json.dumps(store.assist_sam(body)).encode())
            except PermissionError as error:
                return self.reply(json.dumps({"error": str(error)}).encode(), status=403)
            except (KeyError, TypeError, ValueError) as error:
                return self.reply(json.dumps({"error": str(error)}).encode(), status=400)
            except Exception as error:
                return self.reply(json.dumps({"error": str(error)}).encode(), status=500)

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--yolo-weights", default="", help="Optional YOLO-seg .pt weights for live /assist/yolo.")
    parser.add_argument("--sam-weights", default="", help="Optional SAM checkpoint for live /assist/sam.")
    parser.add_argument("--embeddings", default=str(DEFAULT_EMBEDDINGS))
    parser.add_argument("--blind", action="store_true", help="Pure manual mode: hide proposals and tag annotations manual_from_scratch.")
    args = parser.parse_args()
    store = ReviewStore(
        args.package,
        blind=args.blind,
        yolo_weights=args.yolo_weights,
        sam_weights=args.sam_weights,
        embeddings_dir=args.embeddings,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, args.port))
    mode_tag = " [MODO MANUAL PURO]" if args.blind else ""
    print(f"Revisor en http://localhost:{args.port}{mode_tag}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
