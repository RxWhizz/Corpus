"""Propose Au_core / SiO2_outer polygons with SAM for a Label Studio package.

Proposals are written as Label Studio *predictions*, never as annotations: nothing
here becomes training truth until a person submits the task.

An `Au_core` is proposed only where the image shows one: a dark region with a sharp
edge, inside a lighter shell that is itself darker than the background. A solid
sphere darkens gradually towards its centre and must not be reported as a core.
Particles without a visible core are proposed as the neutral `particle` label, which
the importer ignores.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from common_training import portable_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = ROOT / "data" / "annotations" / "label_studio_core_shell_v2_800_visual_reviewed"
DEFAULT_OUT = ROOT / "data" / "annotations" / "label_studio_core_shell_v3_sam"
DEFAULT_WEIGHTS = ROOT / "data" / "models" / "sam_vit_b_01ec64.pth"
MODEL_VERSION = "sam_vit_b_core_shell_v1"

MIN_OUTER_PX = 24
# Below this size a dark blob with a hole is as likely to be a panel letter as a particle.
MIN_PAIR_PX = 40
CORE_AREA_RANGE = (0.03, 0.70)
MIN_CORE_STEP = 0.22
# Thick, dark silica leaves little contrast for the core: accept a smaller step if it is a real edge.
MIN_WEAK_STEP = 0.10
MIN_RELATIVE_STEP = 0.35
MIN_SHARPNESS = 1.6
MIN_SHELL_CONTRAST = 0.12
MIN_CONTAINMENT = 0.95
# Share of the core outline that must have shell next to it.
MIN_ENCLOSURE = 0.85
# Looser limits used only to decide whether an image is worth the slow SAM encoder.
PREFILTER_STEP = 0.08
PREFILTER_SHELL = 0.06
PREFILTER_MAX_RATIO = 0.80

LABEL_CONFIG = """<View>
  <Header value="Corpus Au@SiO2: corrige o aprueba las propuestas de SAM"/>
  <Image name="image" value="$image" zoom="true" zoomControl="true"/>
  <Choices name="image_review" toName="image" choice="single-radio" showInline="true">
    <Choice value="core_shell_candidate"/>
    <Choice value="decorated_or_other"/>
    <Choice value="not_core_shell"/>
    <Choice value="needs_review"/>
  </Choices>
  <PolygonLabels name="particle_masks" toName="image" strokeWidth="2" pointSize="small" opacity="0.25">
    <Label value="Au_core" background="#e53935"/>
    <Label value="SiO2_outer" background="#00acc1"/>
    <Label value="particle" background="#9e9e9e"/>
  </PolygonLabels>
</View>
"""


def polygon_mask(points, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask.astype(bool)


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return np.zeros_like(mask, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def fill_holes(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, -1)
    return filled.astype(bool)


def mask_to_polygon(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    points = cv2.approxPolyDP(contour, 0.004 * cv2.arcLength(contour, True), True)[:, 0, :]
    return points.astype(float) if len(points) >= 3 else None


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], float)


def kernel(radius):
    size = 2 * int(radius) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def erode(mask, radius):
    return cv2.erode(mask.astype(np.uint8), kernel(radius), borderValue=0).astype(bool)


def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), kernel(radius)).astype(bool)


def background_level(gray, particles, outer=None, free=None):
    """Median background, taken next to `outer` when there is enough free space around it."""
    if free is None:
        free = ~dilate(particles, 4)
    if outer is not None:
        ys, xs = np.nonzero(outer)
        if ys.size:
            h, w = gray.shape
            y0, y1 = max(0, int(ys.min()) - 20), min(h, int(ys.max()) + 21)
            x0, x1 = max(0, int(xs.min()) - 20), min(w, int(xs.max()) + 21)
            near = free[y0:y1, x0:x1] & dilate(outer[y0:y1, x0:x1], 16)
            if near.sum() > 200:
                outside = gray[y0:y1, x0:x1][near]
                outside = outside[(outside > 12) & (outside < 252)]
                return float(np.median(outside)) if outside.size > 200 else None
    outside = gray[free]
    # Letterboxing and label boxes are pure black/white and are not the TEM background.
    outside = outside[(outside > 12) & (outside < 252)]
    return float(np.median(outside)) if outside.size > 200 else None


def core_evidence(gray, outer, core, background):
    """Return (ok, metrics) for a candidate core inside an outer particle mask."""
    outer_area, core_area = int(outer.sum()), int((core & outer).sum())
    if not outer_area or core_area < 30:
        return False, {"why": "too_small"}
    ratio = core_area / outer_area
    contained = core_area / max(1, int(core.sum()))
    width = max(1, round(0.06 * np.sqrt(outer_area)))
    inside = core & ~erode(core, width) & erode(core, 1)
    outside = dilate(core, width + 1) & ~dilate(core, 1) & outer
    shell = erode(outer, max(1, width // 2)) & ~dilate(core, 1)
    if min(inside.sum(), outside.sum(), shell.sum()) < 10:
        return False, {"why": "no_shell", "ratio": ratio}
    halo = dilate(core, 3) & ~core
    enclosure = (halo & outer).sum() / max(1, int(halo.sum()))
    span = background - float(np.median(gray[core]))
    if span < 25:
        return False, {"why": "not_dark", "ratio": ratio}
    step = (float(np.median(gray[outside])) - float(np.median(gray[inside]))) / span
    shell_contrast = (background - float(np.median(gray[shell]))) / span
    sharpness = 0.0
    beyond = dilate(core, 2 * width + 1) & ~dilate(core, width + 1) & erode(outer, 2)
    if beyond.sum() >= 10:
        slope = (float(np.median(gray[beyond])) - float(np.median(gray[outside]))) / span
        sharpness = step / max(slope, 0.02)
    weak_but_sharp = (
        step >= MIN_WEAK_STEP
        and step >= MIN_RELATIVE_STEP * max(0.0, 1 - shell_contrast)
        and sharpness >= MIN_SHARPNESS
    )
    ok = (
        CORE_AREA_RANGE[0] <= ratio <= CORE_AREA_RANGE[1]
        and contained >= MIN_CONTAINMENT
        and enclosure >= MIN_ENCLOSURE
        and (step >= MIN_CORE_STEP or weak_but_sharp)
        and shell_contrast >= MIN_SHELL_CONTRAST
    )
    return ok, {"ratio": ratio, "step": step, "shell": shell_contrast, "contained": contained, "sharp": sharpness, "enclosed": enclosure}


def otsu(values):
    return cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]


def dark_region(gray, outer, threshold):
    raw = ((gray <= threshold) & erode(outer, 1)).astype(np.uint8)
    raw = largest_component(cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel(1)))
    return raw, fill_holes(raw) & outer


def is_compact_centred(raw, seed, outer):
    """A textured solid particle gives ragged or off-centre dark patches; a real core does not."""
    points = np.argwhere(seed)[:, ::-1].astype(np.int32)
    hull = cv2.contourArea(cv2.convexHull(points)) if len(points) >= 30 else 0
    if not hull or seed.sum() / hull < 0.9 or raw.sum() / seed.sum() < 0.93:
        return False
    offset = np.linalg.norm(points.mean(0) - np.argwhere(outer)[:, ::-1].mean(0))
    return offset <= 0.2 * np.sqrt(outer.sum() / np.pi)


def dark_core_seed(gray, outer, background):
    """Dark region inside a particle, with its evidence.

    Thick silica can pull the first Otsu level into the shell. A second, darker level is then
    tried, but only accepted for a compact, centred region with a sharp edge.
    """
    first = otsu(gray[outer])
    _, seed = dark_region(gray, outer, first)
    ok, metrics = core_evidence(gray, outer, seed, background)
    metrics["ok"] = ok
    darker = gray[outer & (gray <= first)]
    if ok or darker.size <= 50:
        return seed, metrics
    raw, second = dark_region(gray, outer, otsu(darker))
    if is_compact_centred(raw, second, outer):
        ok, second_metrics = core_evidence(gray, outer, second, background)
        if ok and second_metrics["sharp"] >= MIN_SHARPNESS:
            second_metrics["ok"] = ok
            return second, second_metrics
    return seed, metrics


def best_sam_mask(predictor, box, reference):
    """Pick the SAM mask that best matches the seed; SAM alone cannot know which level we want."""
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    overlaps = [(m & reference).sum() / max(1, (m | reference).sum()) for m in masks]
    index = int(np.argmax(overlaps))
    return fill_holes(largest_component(masks[index])), float(scores[index]), float(overlaps[index])


def yolo_polygons(row, width, height):
    source = row.get("source_path", "").replace("\\", "/")
    if "/images/" not in source:
        return []
    label = (ROOT / portable_path(source.replace("/images/", "/labels/"))).with_suffix(".txt")
    if not label.exists():
        return []
    polygons = []
    for line in label.read_text(encoding="utf-8").splitlines():
        values = np.array(line.split()[1:], float)
        if values.size >= 6:
            polygons.append(values.reshape(-1, 2) * [width, height])
    return polygons


def contrast_outers(gray):
    """Outermost compact dark regions over many grey levels, for images with no existing outline.

    Scanning levels instead of using one threshold keeps pale silica and copes with figure
    panels that have different backgrounds.
    """
    height, width = gray.shape
    kept = []
    occupied = np.zeros(gray.shape, bool)
    # Compact regions first, so touching spheres are split; then irregular ones left uncovered.
    for min_solidity, level in [(s, v) for s in (0.85, 0.60) for v in range(245, 40, -8)]:
        dark = cv2.morphologyEx((gray < level).astype(np.uint8), cv2.MORPH_OPEN, kernel(2))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if min(w, h) < MIN_OUTER_PX or area > 0.4 * width * height:
                continue
            if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
                continue
            region = fill_holes(labels[y : y + h, x : x + w] == index)
            if (occupied[y : y + h, x : x + w] & region).any():
                continue
            contour = np.argwhere(region)[:, ::-1].astype(np.int32)
            if region.sum() / max(1.0, cv2.contourArea(cv2.convexHull(contour))) < min_solidity:
                continue
            pad = 8
            y0, y1 = max(0, y - pad), min(height, y + h + pad)
            x0, x1 = max(0, x - pad), min(width, x + w + pad)
            local = np.zeros((y1 - y0, x1 - x0), bool)
            local[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = region
            ring = dilate(local, 6) & ~dilate(local, 2)
            gray_crop = gray[y0:y1, x0:x1]
            if np.median(gray_crop[ring]) - np.median(gray_crop[local]) < 12:
                continue
            mask = np.zeros(gray.shape, bool)
            mask[y : y + h, x : x + w] = region
            occupied[y : y + h, x : x + w] |= region
            kept.append(mask)
    return kept


def encode(predictor, rgb, cache_path):
    """Set the image on the predictor, reusing a stored embedding: encoding is ~90% of the run time."""
    import torch

    if cache_path is not None and cache_path.exists():
        features = torch.from_numpy(np.load(cache_path)).float()
        predictor.reset_image()
        predictor.original_size = rgb.shape[:2]
        predictor.input_size = predictor.transform.get_preprocess_shape(*rgb.shape[:2], predictor.model.image_encoder.img_size)
        predictor.features, predictor.is_image_set = features, True
        return
    predictor.set_image(rgb)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(".tmp.npy")
        np.save(temporary, predictor.features.half().numpy())
        temporary.replace(cache_path)


def propose(path, row, predictor, cache_path=None):
    rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    gray = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 5)
    height, width = gray.shape
    polygons = yolo_polygons(row, width, height)
    if polygons:
        outers = [(polygon_mask(p, gray.shape), 1.0) for p in polygons]
        outline_source = "existing_outline"
    else:
        outers = [(mask, None) for mask in contrast_outers(gray)]
        outline_source = "sam_from_contrast"
    result = {"width": width, "height": height, "outline_source": outline_source, "particles": []}
    if not outers:
        return {**result, "sam_used": False}
    union = np.any([mask for mask, _ in outers], axis=0)
    free_bg = ~dilate(union, 4)
    encoded = False
    for outer, outer_score in outers:
        if not outer.any():
            continue
        if outer_score is None:
            if not encoded:
                encode(predictor, rgb, cache_path)
                encoded = True
            refined, outer_score, overlap = best_sam_mask(predictor, mask_box(outer), outer)
            outer_score = round(outer_score, 3)
            if overlap >= 0.7:
                outer = refined
        box = mask_box(outer)
        background = background_level(gray, union, outer, free=free_bg)
        entry = {"outer": None, "core": None, "score": outer_score}
        polygon = mask_to_polygon(outer)
        if polygon is None:
            continue
        entry["outer"] = polygon.tolist()
        clipped = box[0] <= 1 or box[1] <= 1 or box[2] >= width - 2 or box[3] >= height - 2
        if background is not None and not clipped and min(box[2] - box[0], box[3] - box[1]) >= MIN_PAIR_PX:
            pad = 24
            y0, y1 = max(0, int(box[1]) - pad), min(height, int(box[3]) + pad + 1)
            x0, x1 = max(0, int(box[0]) - pad), min(width, int(box[2]) + pad + 1)
            gray_crop = gray[y0:y1, x0:x1]
            outer_crop = outer[y0:y1, x0:x1]
            seed_crop, hint = dark_core_seed(gray_crop, outer_crop, background)
            if (
                hint.get("step", 0) >= PREFILTER_STEP
                and hint.get("shell", 0) >= PREFILTER_SHELL
                and hint["ratio"] <= PREFILTER_MAX_RATIO
            ):
                if not encoded:
                    encode(predictor, rgb, cache_path)
                    encoded = True
                seed = np.zeros(gray.shape, bool)
                seed[y0:y1, x0:x1] = seed_crop
                core, score, overlap = best_sam_mask(predictor, mask_box(seed), seed)
                core &= outer
                ok, metrics = core_evidence(gray_crop, outer_crop, core[y0:y1, x0:x1], background)
                entry["evidence"] = {k: v if isinstance(v, str) else round(v, 3) for k, v in metrics.items()}
                entry["evidence"]["seed_iou"] = round(overlap, 3)
                if ok and overlap >= 0.6:
                    core_polygon = mask_to_polygon(core)
                    if core_polygon is not None:
                        entry["core"] = core_polygon.tolist()
                        entry["score"] = round(min(outer_score, score), 3)
        result["particles"].append(entry)
    result["sam_used"] = encoded
    return result


def image_choice(proposal):
    particles = proposal["particles"]
    cores = sum(1 for item in particles if item["core"])
    if not particles:
        return "needs_review"
    if cores and cores / len(particles) >= 0.3:
        return "core_shell_candidate"
    return "needs_review" if cores else "not_core_shell"


def ls_polygon(points, label, width, height, score):
    percent = [[round(100 * x / width, 4), round(100 * y / height, 4)] for x, y in points]
    return {
        "from_name": "particle_masks",
        "to_name": "image",
        "type": "polygonlabels",
        "original_width": width,
        "original_height": height,
        "score": score,
        "value": {"points": percent, "polygonlabels": [label]},
    }


def task_with_proposal(task, proposal):
    choice = image_choice(proposal)
    width, height = proposal["width"], proposal["height"]
    results = [
        {"from_name": "image_review", "to_name": "image", "type": "choices", "value": {"choices": [choice]}}
    ]
    for item in proposal["particles"]:
        paired = item["core"] is not None
        label = "SiO2_outer" if paired else "particle"
        results.append(ls_polygon(item["outer"], label, width, height, item["score"]))
        if paired:
            results.append(ls_polygon(item["core"], "Au_core", width, height, item["score"]))
    scores = [item["score"] for item in proposal["particles"] if item["core"]]
    task = json.loads(json.dumps(task))
    task.pop("annotations", None)
    task["data"]["review_label"] = choice
    task["predictions"] = [
        {"model_version": MODEL_VERSION, "score": round(float(np.mean(scores)), 3) if scores else 0.0, "result": results}
    ]
    return task


def draw_overlay(image, proposal):
    canvas = image.copy()
    for item in proposal["particles"]:
        color = (193, 172, 0) if item["core"] else (150, 150, 150)
        cv2.polylines(canvas, [np.round(item["outer"]).astype(np.int32)], True, color, 2)
        if item["core"]:
            cv2.polylines(canvas, [np.round(item["core"]).astype(np.int32)], True, (53, 57, 229), 2)
    return canvas


def load_sam(weights, threads):
    import torch
    from segment_anything import SamPredictor, sam_model_registry

    torch.set_num_threads(threads)
    model = sam_model_registry["vit_b"](checkpoint=str(weights)).eval()
    return SamPredictor(model)


def run_shard(args, rows):
    import torch

    predictor = load_sam(args.weights, args.threads)
    cache = Path(args.out) / "proposals"
    cache.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows):
        target = cache / f"{row['image_id']}.json"
        if index % args.shards != args.shard or (target.exists() and not args.force):
            continue
        with torch.inference_mode():
            proposal = propose(
                Path(args.package) / "images" / row["file_name"],
                row,
                predictor,
                Path(args.embeddings) / f"{row['image_id']}.npy" if args.embeddings else None,
            )
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(proposal), encoding="utf-8")
        temporary.replace(target)


def assemble(args, rows):
    package, out = Path(args.package), Path(args.out)
    tasks = {t["meta"]["image_id"]: t for t in json.loads((package / "tasks.json").read_text(encoding="utf-8"))}
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    entries = []
    for row in rows:
        cached = out / "proposals" / f"{row['image_id']}.json"
        if not cached.exists():
            raise SystemExit(f"Missing proposal for {row['image_id']}; run without --assemble-only first.")
        proposal = json.loads(cached.read_text(encoding="utf-8"))
        source = package / "images" / row["file_name"]
        shutil.copy2(source, out / "images" / row["file_name"])
        cv2.imwrite(str(out / "overlays" / row["file_name"]), draw_overlay(cv2.imread(str(source)), proposal))
        cores = sum(1 for item in proposal["particles"] if item["core"])
        entries.append((image_choice(proposal), cores, row, task_with_proposal(tasks[row["image_id"]], proposal), proposal))
    order = {"core_shell_candidate": 0, "needs_review": 1, "not_core_shell": 2}
    entries.sort(key=lambda e: (order[e[0]], -e[1], e[2]["image_id"]))
    (out / "tasks.json").write_text(json.dumps([e[3] for e in entries], indent=1), encoding="utf-8")
    (out / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["review_order", "image_id", "file_name", "source_pdf", "proposed_choice", "particles", "pairs", "outline_source"])
        for position, (choice, cores, row, _, proposal) in enumerate(entries, start=1):
            source = portable_path(row["source_pdf"]).name
            writer.writerow(
                [position, row["image_id"], row["file_name"], source, choice, len(proposal["particles"]), cores, proposal["outline_source"]]
            )
    summary = {"images": len(entries), "pairs": sum(e[1] for e in entries)}
    for choice in order:
        summary[choice] = sum(1 for e in entries if e[0] == choice)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", default=str(DEFAULT_PACKAGE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--only", default="", help="Comma-separated image id suffixes, for trials.")
    parser.add_argument("--embeddings", default=str(ROOT / "data" / "interim" / "sam_embeddings"))
    parser.add_argument("--force", action="store_true", help="Recompute cached proposals.")
    parser.add_argument("--propose-only", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()

    with (Path(args.package) / "manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if args.only:
        wanted = tuple(args.only.split(","))
        rows = [row for row in rows if row["image_id"].endswith(wanted)]
    if not args.assemble_only:
        run_shard(args, rows)
    if not args.propose_only:
        print(json.dumps(assemble(args, rows)))


if __name__ == "__main__":
    main()
