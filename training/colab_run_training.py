import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def run(command):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.check_call([str(part) for part in command])


def ensure_ultralytics():
    try:
        import ultralytics  # noqa: F401
        return
    except Exception:
        run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])


def resolve_project_dir():
    drive_dir = Path("/content/drive/MyDrive")
    if drive_dir.exists():
        return drive_dir / "corpus_runs"
    return Path("/content/corpus_runs") if Path("/content").exists() else Path("runs")


def extract_bundle(bundle_path, work_dir):
    bundle_path = Path(bundle_path)
    if not bundle_path.exists():
        raise SystemExit(f"Bundle not found: {bundle_path}")
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "r") as archive:
        archive.extractall(work_dir)
    dataset_dir = work_dir / "dataset"
    if not (dataset_dir / "data.yaml").exists():
        raise SystemExit(f"Bundle does not contain dataset/data.yaml: {bundle_path}")
    return dataset_dir


def patch_data_yaml(dataset_dir):
    dataset_dir = Path(dataset_dir)
    yaml_path = dataset_dir / "data.yaml"
    abs_path = dataset_dir.resolve().as_posix()
    lines = yaml_path.read_text(encoding="utf-8").splitlines()

    def has_images(split):
        d = dataset_dir / "images" / split
        return d.exists() and any(d.iterdir())

    patched = []
    for line in lines:
        if line.startswith("path:"):
            patched.append(f"path: {abs_path}")
        elif line.startswith("val:") and not has_images("val"):
            patched.append("val: images/train")
        elif line.startswith("test:") and not has_images("test"):
            patched.append("test: images/train")
        else:
            patched.append(line)
    yaml_path.write_text("\n".join(patched) + "\n", encoding="utf-8")


def resolve_dataset(args):
    if args.bundle:
        dataset_dir = extract_bundle(args.bundle, args.work_dir)
    elif args.dataset:
        dataset_dir = Path(args.dataset)
        if not (dataset_dir / "data.yaml").exists():
            raise SystemExit(f"Dataset does not contain data.yaml: {dataset_dir}")
    else:
        raise SystemExit("Provide --bundle or --dataset.")
    patch_data_yaml(dataset_dir)
    return dataset_dir


def class_names_from_data_yaml(data_yaml):
    if not data_yaml.exists():
        return ["Au_core", "SiO2_outer"]
    names = {}
    in_names = False
    for raw_line in data_yaml.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if re.match(r"^\s*names\s*:", line):
            in_names = True
            continue
        if in_names:
            if not line.strip():
                continue
            if not raw_line.startswith((" ", "\t")):
                break
            match = re.match(r"^\s*(\d+)\s*:\s*(.+?)\s*$", raw_line)
            if match:
                names[int(match.group(1))] = match.group(2).strip().strip("'\"")
    if not names:
        return ["Au_core", "SiO2_outer"]
    return [names[index] for index in sorted(names)]


def audit_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    errors = []
    warnings = []
    counts = {"train": 0, "val": 0, "test": 0}
    data_yaml = dataset_dir / "data.yaml"
    class_names = class_names_from_data_yaml(data_yaml)
    class_counts = dict.fromkeys(class_names, 0)
    label_rows = 0

    if not data_yaml.exists():
        errors.append("Missing data.yaml.")

    for split in counts:
        image_dir = dataset_dir / "images" / split
        label_dir = dataset_dir / "labels" / split
        images = sorted(path for path in image_dir.glob("*") if path.is_file()) if image_dir.exists() else []
        counts[split] = len(images)
        for image in images:
            label = label_dir / f"{image.stem}.txt"
            if not label.exists():
                errors.append(f"Missing label for {image}.")
                continue
            lines = [line.strip() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                errors.append(f"Empty label file for {image}.")
                continue
            for line_number, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) < 7 or len(parts) % 2 == 0:
                    errors.append(f"Invalid polygon line {label}:{line_number}.")
                    continue
                try:
                    class_id = int(parts[0])
                    coords = [float(value) for value in parts[1:]]
                except ValueError:
                    errors.append(f"Non-numeric label values {label}:{line_number}.")
                    continue
                if class_id < 0 or class_id >= len(class_names):
                    errors.append(f"Invalid class id {class_id} in {label}:{line_number}.")
                else:
                    class_counts[class_names[class_id]] += 1
                if any(value < 0 or value > 1 for value in coords):
                    errors.append(f"Coordinates outside [0,1] in {label}:{line_number}.")
                label_rows += 1

    if counts["train"] == 0:
        errors.append("No training images.")
    if counts["val"] == 0:
        warnings.append("No validation images. OK for smoke, not for v0.")

    result = {
        "ok": not errors,
        "counts": counts,
        "class_counts": class_counts,
        "label_rows": label_rows,
        "errors": errors,
        "warnings": warnings,
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def load_segment_model(preferred, fallback):
    from ultralytics import YOLO

    try:
        print(f"Loading {preferred}")
        return YOLO(preferred), preferred
    except Exception as exc:
        print(f"Could not load {preferred}: {exc}")
        print(f"Falling back to {fallback}")
        return YOLO(fallback), fallback


def train(dataset_dir, args):
    ensure_ultralytics()
    preferred_full = getattr(args, "weights", "") or args.full_model
    model_name = preferred_full if args.full and not args.smoke_only else args.smoke_model
    model, loaded_name = load_segment_model(model_name, args.fallback_model)
    project = Path(args.project) if args.project else resolve_project_dir()
    project.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs if args.full and not args.smoke_only else 1
    batch = args.batch if args.full and not args.smoke_only else args.smoke_batch
    run_name = args.name if args.full and not args.smoke_only else "smoke_yolo_seg"
    train_kwargs = {
        "data": str(Path(dataset_dir) / "data.yaml"),
        "epochs": epochs,
        "imgsz": args.imgsz,
        "batch": batch,
        "patience": args.patience,
        "project": str(project),
        "name": run_name,
        "device": args.device,
        "seed": int(getattr(args, "seed", 0)),
        "flipud": float(getattr(args, "flipud", 0.0)),
        "degrees": float(getattr(args, "degrees", 0.0)),
        "save_period": int(getattr(args, "save_period", 10)),
        # A core lies inside its shell. Merged masks would cut the core out of SiO2_outer,
        # which must stay the full particle outline used for D_total.
        "overlap_mask": False,
    }
    max_hours = float(getattr(args, "time", 0.0) or 0.0)
    if max_hours > 0:
        train_kwargs["time"] = max_hours

    results = model.train(**train_kwargs)
    print({"model": loaded_name, "project": str(project), "results": str(results)}, flush=True)
    if args.full and not args.smoke_only and any((Path(dataset_dir) / "images" / "test").glob("*")):
        evaluate_on_test(dataset_dir, project, run_name, args)


def _read_yolo_polygons(label_path, width, height):
    """Parse YOLO-seg polygon lines into ``[(class_id, contour), ...]``."""
    import numpy as np

    instances = []
    if not label_path.exists():
        return instances
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or len(parts) % 2 == 0:
            continue
        cls_id = int(parts[0])
        coords = np.asarray([float(v) for v in parts[1:]], dtype=float).reshape(-1, 2)
        coords[:, 0] *= width
        coords[:, 1] *= height
        contour = np.round(coords).astype(np.int32).reshape(-1, 1, 2)
        instances.append((cls_id, contour))
    return instances


def evaluate_metrology_on_test(dataset_dir, best_weights, run_dir, args):
    """Compute per-class diameter, t_shell, per-image bias, cleanup and bbox-clip diagnostics."""
    try:
        import cv2
        import numpy as np
        from ultralytics import YOLO
    except Exception:
        return None

    model = YOLO(str(best_weights))
    if not hasattr(model, "predict"):
        return None

    try:
        root_dir = Path(__file__).resolve().parents[1]
        if str(root_dir) not in sys.path:
            sys.path.insert(0, str(root_dir))
        from corpus.segmentation.backends import contour_bbox_clip_fraction
        from corpus.segmentation.cleanup import DEFAULT_OPENING_FRACTION, clean_instance_mask
    except Exception:
        contour_bbox_clip_fraction = None
        clean_instance_mask = None
        DEFAULT_OPENING_FRACTION = 0.2

    test_images = sorted((Path(dataset_dir) / "images" / "test").glob("*"))
    label_dir = Path(dataset_dir) / "labels" / "test"
    class_names = class_names_from_data_yaml(Path(dataset_dir) / "data.yaml")

    def _mask_from_contour(shape, contour):
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, thickness=-1)
        return mask.astype(bool)

    def _touches_border(mask):
        return bool(mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any())

    def _equiv_d(area):
        return float(2.0 * np.sqrt(area / np.pi)) if area > 0 else 0.0

    def _score_variant(apply_cleanup):
        per_class = {name: {"ref": 0, "pred": 0, "matched": 0, "ious": [], "signed": [], "abs": [], "img_biases": []} for name in class_names}
        shell_signed, shell_abs, clips = [], [], []
        for img_path in test_images:
            if not img_path.is_file():
                continue
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            gt_all = _read_yolo_polygons(label_dir / f"{img_path.stem}.txt", w, h)
            pred_res = model.predict(
                frame,
                conf=0.25,
                imgsz=args.imgsz,
                device=args.device or None,
                retina_masks=True,
                verbose=False,
            )
            res = pred_res[0] if pred_res else None
            pred_by_cls = {idx: [] for idx in range(len(class_names))}
            if res is not None and getattr(res, "masks", None) is not None and res.masks.data is not None:
                masks_np = res.masks.data.cpu().numpy() if hasattr(res.masks.data, "cpu") else np.asarray(res.masks.data)
                cls_np = res.boxes.cls.cpu().numpy() if hasattr(res.boxes.cls, "cpu") else np.asarray(res.boxes.cls)
                xyxy_np = res.boxes.xyxy.cpu().numpy() if hasattr(res.boxes.xyxy, "cpu") else np.asarray(res.boxes.xyxy)
                for idx, raw in enumerate(masks_np):
                    m = raw > 0.5
                    if m.shape != (h, w):
                        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                    if apply_cleanup and clean_instance_mask is not None:
                        m = clean_instance_mask(m, opening_fraction=DEFAULT_OPENING_FRACTION)
                    if not m.any():
                        continue
                    cid = int(cls_np[idx])
                    if cid in pred_by_cls:
                        pred_by_cls[cid].append(m)
                        if contour_bbox_clip_fraction is not None and idx < len(xyxy_np):
                            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if cnts:
                                clips.append(contour_bbox_clip_fraction(max(cnts, key=cv2.contourArea), xyxy_np[idx], frame.shape))

            matched_by_name = {}
            for cid, cname in enumerate(class_names):
                gt_masks = [_mask_from_contour((h, w), c) for g_cid, c in gt_all if g_cid == cid]
                pr_masks = pred_by_cls.get(cid, [])
                bucket = per_class[cname]
                bucket["ref"] += len(gt_masks)
                bucket["pred"] += len(pr_masks)
                cands = []
                for gi, gm in enumerate(gt_masks):
                    ga = int(gm.sum())
                    for pi, pm in enumerate(pr_masks):
                        pa = int(pm.sum())
                        inter = int((gm & pm).sum())
                        if inter and ga and pa:
                            iou = inter / (ga + pa - inter)
                            if iou >= 0.5:
                                cands.append((iou, gi, pi))
                cands.sort(key=lambda x: x[0], reverse=True)
                used_g, used_p, img_signed, matched = set(), set(), [], []
                for iou, gi, pi in cands:
                    if gi in used_g or pi in used_p:
                        continue
                    used_g.add(gi)
                    used_p.add(pi)
                    gm, pm = gt_masks[gi], pr_masks[pi]
                    bucket["matched"] += 1
                    bucket["ious"].append(iou)
                    border = _touches_border(gm) or _touches_border(pm)
                    gd, pd = _equiv_d(int(gm.sum())), _equiv_d(int(pm.sum()))
                    ys, xs = np.nonzero(gm)
                    matched.append((gd, pd, border, float(xs.mean()), float(ys.mean())))
                    if not border and gd > 0:
                        rel = (pd - gd) / gd
                        bucket["signed"].append(rel)
                        bucket["abs"].append(abs(rel))
                        img_signed.append(rel)
                if img_signed:
                    bucket["img_biases"].append(float(np.mean(img_signed)))
                matched_by_name[cname] = matched

            cores = [m for m in matched_by_name.get("Au_core", []) if not m[2]]
            outers = [m for m in matched_by_name.get("SiO2_outer", []) if not m[2]]
            used_c = set()
            for ogd, opd, _, ox, oy in outers:
                best = None
                for ci, (cgd, cpd, _, cx, cy) in enumerate(cores):
                    if ci in used_c:
                        continue
                    dist = float(np.hypot(cx - ox, cy - oy))
                    if dist <= ogd * 0.5 and (best is None or dist < best[0]):
                        best = (dist, ci, cgd, cpd)
                if best is not None:
                    _, ci, cgd, cpd = best
                    used_c.add(ci)
                    gt_t = (ogd - cgd) / 2.0
                    pr_t = max(0.0, (opd - cpd) / 2.0)
                    if gt_t > 0:
                        rel = (pr_t - gt_t) / gt_t
                        shell_signed.append(rel)
                        shell_abs.append(abs(rel))

        summary = {"per_class": {}, "mean_bbox_clip_fraction": round(float(np.mean(clips)), 4) if clips else None}
        for cname, b in per_class.items():
            summary["per_class"][cname] = {
                "ref": b["ref"],
                "pred": b["pred"],
                "matched": b["matched"],
                "precision": round(b["matched"] / b["pred"], 4) if b["pred"] else None,
                "recall": round(b["matched"] / b["ref"], 4) if b["ref"] else None,
                "mean_iou": round(float(np.mean(b["ious"])), 4) if b["ious"] else None,
                "bias_pct": round(float(np.mean(b["signed"])) * 100.0, 2) if b["signed"] else None,
                "median_abs_err_pct": round(float(np.median(b["abs"])) * 100.0, 2) if b["abs"] else None,
                "p90_abs_err_pct": round(float(np.percentile(b["abs"], 90)) * 100.0, 2) if b["abs"] else None,
                "per_image_bias_pct_range": (
                    [round(min(b["img_biases"]) * 100.0, 2), round(max(b["img_biases"]) * 100.0, 2)]
                    if b["img_biases"]
                    else []
                ),
            }
        if shell_abs:
            summary["t_shell_pct"] = {
                "count": len(shell_abs),
                "bias_pct": round(float(np.mean(shell_signed)) * 100.0, 2),
                "median_abs_err_pct": round(float(np.median(shell_abs)) * 100.0, 2),
                "p90_abs_err_pct": round(float(np.percentile(shell_abs, 90)) * 100.0, 2),
            }
        return summary

    report_payload = {"raw": _score_variant(False)}
    if clean_instance_mask is not None:
        report_payload["cleaned"] = _score_variant(True)
    target = Path(run_dir) / "test_metrology_report.json"
    target.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return target


def evaluate_on_test(dataset_dir, project, run_name, args):
    """Score the best weights on the held-out sources, which training and early stopping never see."""
    from ultralytics import YOLO

    runs = sorted(Path(project).glob(f"{run_name}*/weights/best.pt"), key=lambda path: path.stat().st_mtime)
    if not runs:
        raise SystemExit(f"No best.pt found under {project}.")
    best_weights = runs[-1]
    run_dir = best_weights.parents[1]
    metrics = YOLO(str(best_weights)).val(
        data=str(Path(dataset_dir) / "data.yaml"),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        overlap_mask=False,
        project=str(project),
        name=f"{run_dir.name}_test",
    )
    scores = {key: round(float(value), 4) for key, value in metrics.results_dict.items()}
    report = run_dir / "test_metrics.json"
    report.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    metrology_report = evaluate_metrology_on_test(dataset_dir, best_weights, run_dir, args)
    print(
        {
            "test_metrics": scores,
            "report": str(report),
            "metrology_report": str(metrology_report) if metrology_report else "",
        },
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Run Corpus YOLO-Seg training from a Colab bundle or dataset folder.")
    parser.add_argument("--bundle", default="", help="Path to corpus_colab_training_bundle.zip.")
    parser.add_argument("--dataset", default="", help="Path to a prepared YOLO-seg dataset folder.")
    parser.add_argument("--work-dir", default="/content/corpus_bundle" if Path("/content").exists() else "colab_bundle_work")
    parser.add_argument("--project", default="")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--smoke-model", default="yolo11n-seg.pt")
    parser.add_argument("--full-model", default="yolo11s-seg.pt")
    parser.add_argument("--weights", default="", help="Optional initial weights (.pt) overriding --full-model (e.g. EM pretraining).")
    parser.add_argument("--fallback-model", default="yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--smoke-batch", type=int, default=2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability (default 0.0 per 5-fold CV).")
    parser.add_argument("--degrees", type=float, default=0.0, help="Random rotation range in degrees (default 0.0 per 5-fold CV).")
    parser.add_argument("--save-period", type=int, default=10, help="Checkpoint interval in epochs (-1 disables).")
    parser.add_argument("--time", type=float, default=0.0, help="Optional max training wall time in hours (0 disables).")
    parser.add_argument("--device", default="", help="Ultralytics device string, e.g. cpu, 0, or 0,1.")
    parser.add_argument("--name", default="corpus_yolo_seg_v0")
    args = parser.parse_args()

    dataset_dir = resolve_dataset(args)
    audit = audit_dataset(dataset_dir)
    if not audit["ok"]:
        raise SystemExit("Dataset audit failed.")
    if args.audit_only:
        return
    train(dataset_dir, args)


if __name__ == "__main__":
    main()
