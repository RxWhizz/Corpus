"""Two-stage Mask R-CNN (ResNet50-FPN v2) baseline on Corpus fixed COCO splits.

Trains on the exact same article-level split (``configs/splits_v10.csv``) as
YOLO11-seg and exports validation/test predictions in COCO polygon format so
``training/benchmark_segmentation_backends.py --predictions-coco`` scores both
architectures with identical metrology metrics (F1, IoU, diameter and t_shell).
"""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from common_training import CLASS_NAMES, category_mapping, load_json, resolve_image_path, write_json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.segmentation.cleanup import DEFAULT_OPENING_FRACTION, clean_instance_mask  # noqa: E402


def _load_splits_csv(path):
    mapping = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            src = str(row.get("source_id") or "").strip()
            split = str(row.get("split") or "").strip()
            if src and split:
                mapping[src] = split
    return mapping


def _source_id_of(image):
    meta = image.get("metadata") or {}
    return str(image.get("source_id") or meta.get("source_id") or "").strip()


def _polygons_to_mask(polygons, height, width):
    mask = np.zeros((height, width), dtype=np.uint8)
    for polygon in polygons or []:
        pts = np.asarray(list(zip(polygon[0::2], polygon[1::2])), dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 1)
    return mask


def mask_to_coco_polygons(mask_bool, min_area_px=4.0):
    """Convert a boolean instance mask into a list of COCO polygon float lists."""
    contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_px or len(cnt) < 3:
            continue
        flat = cnt.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])
    return polygons


def collect_split_records(coco_path, splits_csv, split_name, image_root=""):
    """Collect annotated image records for one split (unlisted sources go to train)."""
    coco_path = Path(coco_path)
    coco = load_json(coco_path)
    cat_map, unknown = category_mapping(coco.get("categories", []))
    if unknown:
        raise SystemExit(f"Unsupported COCO categories: {unknown}")
    splits_map = _load_splits_csv(splits_csv)

    anns_by_img = defaultdict(list)
    for ann in coco.get("annotations", []):
        cat_id = ann.get("category_id")
        if cat_id not in cat_map:
            continue
        if not ann.get("segmentation"):
            continue
        anns_by_img[ann.get("image_id")].append(
            {
                "class_idx": cat_map[cat_id],  # 0=Au_core, 1=SiO2_outer
                "segmentation": ann["segmentation"],
            }
        )

    records = []
    for image in coco.get("images", []):
        src = _source_id_of(image)
        assigned = splits_map.get(src, "train")
        if assigned != split_name:
            continue
        anns = anns_by_img.get(image.get("id"))
        if not anns:
            continue
        resolved = resolve_image_path(image.get("file_name", ""), coco_path, image_root=image_root or None)
        if not resolved:
            continue
        records.append(
            {
                "image_id": image.get("id"),
                "file_name": image.get("file_name", ""),
                "resolved_path": str(resolved),
                "source_id": src,
                "annotations": anns,
            }
        )
    return records


def _seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_maskrcnn_model(num_classes=3, pretrained=True, min_size=800, max_size=1024):
    """Build Torchvision Mask R-CNN ResNet50-FPN v2 for background + 2 Corpus classes."""
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn_v2(
        weights=weights,
        min_size=min_size,
        max_size=max_size,
        box_detections_per_img=250,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def _make_dataset(records, horizontal_flip=False):
    import torch
    from torch.utils.data import Dataset

    class _CorpusMaskDataset(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, idx):
            rec = records[idx]
            bgr = cv2.imread(rec["resolved_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Could not read image: {rec['resolved_path']}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]

            masks, boxes, labels = [], [], []
            for ann in rec["annotations"]:
                m = _polygons_to_mask(ann["segmentation"], h, w)
                ys, xs = np.nonzero(m)
                if xs.size == 0:
                    continue
                x1, x2 = float(xs.min()), float(xs.max())
                y1, y2 = float(ys.min()), float(ys.max())
                if x2 <= x1 or y2 <= y1:
                    continue
                masks.append(m)
                boxes.append([x1, y1, x2, y2])
                labels.append(int(ann["class_idx"]) + 1)  # 1=Au_core, 2=SiO2_outer

            if horizontal_flip and random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                masks = [np.ascontiguousarray(m[:, ::-1]) for m in masks]
                boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

            img_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
            if boxes:
                boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
                labels_t = torch.as_tensor(labels, dtype=torch.int64)
                masks_t = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
                area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
            else:
                boxes_t = torch.zeros((0, 4), dtype=torch.float32)
                labels_t = torch.zeros((0,), dtype=torch.int64)
                masks_t = torch.zeros((0, h, w), dtype=torch.uint8)
                area_t = torch.zeros((0,), dtype=torch.float32)

            target = {
                "boxes": boxes_t,
                "labels": labels_t,
                "masks": masks_t,
                "image_id": torch.tensor([idx]),
                "area": area_t,
                "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
            }
            return img_tensor, target

    return _CorpusMaskDataset()


def export_predictions_coco(
    model,
    records,
    out_path,
    device,
    score_threshold=0.25,
    mask_threshold=0.5,
    apply_cleanup=True,
    opening_fraction=DEFAULT_OPENING_FRACTION,
):
    """Run inference on ``records`` and write COCO polygon predictions."""
    import torch

    model.eval()
    images_out = []
    annotations_out = []
    ann_id = 1

    with torch.no_grad():
        for rec in records:
            bgr = cv2.imread(rec["resolved_path"], cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            images_out.append({"id": rec["image_id"], "file_name": rec["file_name"], "width": w, "height": h})
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = (torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0).to(device)
            pred = model([tensor])[0]

            scores = pred["scores"].detach().cpu().numpy()
            labels = pred["labels"].detach().cpu().numpy()
            boxes = pred["boxes"].detach().cpu().numpy()
            masks = pred["masks"].detach().cpu().numpy()

            for score, label, box, raw_mask in zip(scores, labels, boxes, masks, strict=True):
                if float(score) < score_threshold:
                    continue
                cls_idx = int(label) - 1
                if cls_idx not in (0, 1):
                    continue
                mask_bool = raw_mask[0] >= mask_threshold
                if apply_cleanup:
                    mask_bool = clean_instance_mask(mask_bool, opening_fraction=opening_fraction)
                if not mask_bool.any():
                    continue
                polygons = mask_to_coco_polygons(mask_bool)
                if not polygons:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                annotations_out.append(
                    {
                        "id": ann_id,
                        "image_id": rec["image_id"],
                        "file_name": rec["file_name"],
                        "category_id": cls_idx,
                        "segmentation": polygons,
                        "bbox": [round(x1, 2), round(y1, 2), round(max(0.0, x2 - x1), 2), round(max(0.0, y2 - y1), 2)],
                        "area": float(mask_bool.sum()),
                        "score": round(float(score), 4),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1

    payload = {
        "categories": [{"id": idx, "name": name} for idx, name in enumerate(CLASS_NAMES)],
        "images": images_out,
        "annotations": annotations_out,
    }
    write_json(out_path, payload)
    return payload


def _eval_loss(model, loader, device):
    import torch

    # Torchvision only returns losses in train mode, but there BatchNorm would also
    # learn its running statistics from the validation images. Keep those layers frozen.
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    losses = []
    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            total = sum(loss for loss in loss_dict.values())
            losses.append(float(total.item()))
    return float(np.mean(losses)) if losses else float("inf")


def train_baseline(args):
    import torch
    from torch.utils.data import DataLoader

    _seed_everything(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_records = collect_split_records(args.coco, args.splits_csv, "train", image_root=args.image_root)
    val_records = collect_split_records(args.coco, args.splits_csv, "val", image_root=args.image_root)
    test_records = collect_split_records(args.coco, args.splits_csv, "test", image_root=args.image_root)
    if args.smoke_only:
        train_records = train_records[:4]
        val_records = val_records[:2]
        test_records = test_records[:2]
    if not train_records:
        raise SystemExit("No training records resolved for Mask R-CNN baseline.")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    def collate(batch):
        return tuple(zip(*batch, strict=True))

    train_loader = DataLoader(
        _make_dataset(train_records, horizontal_flip=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate,
    )
    val_loader = (
        DataLoader(
            _make_dataset(val_records, horizontal_flip=False),
            batch_size=1,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate,
        )
        if val_records
        else None
    )

    model = build_maskrcnn_model(
        num_classes=len(CLASS_NAMES) + 1,
        pretrained=not args.no_pretrained,
        min_size=args.min_size,
        max_size=args.max_size,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    epochs = 1 if args.smoke_only else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=args.lr * 0.01)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_loss = float("inf")
    best_weights = out_dir / "weights" / "best.pt"  # same layout as YOLO runs, so packaging keeps it
    best_weights.parent.mkdir(parents=True, exist_ok=True)
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
                loss.backward()
                optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        train_loss = float(np.mean(train_losses)) if train_losses else float("inf")
        val_loss = _eval_loss(model, val_loader, device) if val_loader is not None else train_loss
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4)})
        print(f"epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}", flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            stale_epochs = 0
            torch.save(model.state_dict(), best_weights)
        else:
            stale_epochs += 1
            if args.patience > 0 and stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch} (patience={args.patience}).", flush=True)
                break

    if best_weights.exists():
        model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))

    val_pred_path = out_dir / "val_predictions_coco.json"
    test_pred_path = out_dir / "test_predictions_coco.json"
    if val_records:
        export_predictions_coco(
            model,
            val_records,
            val_pred_path,
            device,
            score_threshold=args.confidence,
            apply_cleanup=not args.no_cleanup,
        )
    if test_records and not args.skip_test_export:
        export_predictions_coco(
            model,
            test_records,
            test_pred_path,
            device,
            score_threshold=args.confidence,
            apply_cleanup=not args.no_cleanup,
        )

    summary = {
        "ok": True,
        "device": str(device),
        "seed": args.seed,
        "counts": {"train": len(train_records), "val": len(val_records), "test": len(test_records)},
        "best_val_loss": round(best_loss, 4),
        "weights": str(best_weights),
        "val_predictions": str(val_pred_path) if val_records else "",
        "test_predictions": str(test_pred_path) if (test_records and not args.skip_test_export) else "",
        "history": history,
    }
    write_json(out_dir / "training_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coco", required=True, help="Master COCO JSON (e.g. data/annotations/union_v10_coco.json).")
    parser.add_argument("--splits-csv", required=True, help="Fixed splits CSV (e.g. configs/splits_v10.csv).")
    parser.add_argument("--out", default="runs/maskrcnn_baseline")
    parser.add_argument("--image-root", default="", help="Optional fallback directory for image files.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--min-size", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-test-export", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    train_baseline(args)


if __name__ == "__main__":
    main()
