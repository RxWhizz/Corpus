"""Automatic labelling of SAM proposals by a reviewing agent, with human quality control.

    sheets   numbered pictures of the proposals for the agent to judge
    apply    turn the agent's decisions into labels and hold out a random sample for a person
    report   compare the person's answers on that sample with the agent's

Agent labels and human labels stay distinguishable through `meta.reviewed_by`, and the
held-out sample is left out of the agent's labels until a person has reviewed it.
"""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from propose_masks_sam import (
    DEFAULT_OUT,
    DEFAULT_WEIGHTS,
    LABEL_CONFIG,
    best_sam_mask,
    encode,
    load_sam,
    ls_polygon,
    mask_to_polygon,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.segmentation import DEFAULT_OPENING_FRACTION, clean_instance_mask  # noqa: E402

DEFAULT_QC = ROOT / "data" / "annotations" / "label_studio_core_shell_v3_qc"
EMBEDDINGS = ROOT / "data" / "interim" / "sam_embeddings"
CHOICES = {"core_shell_candidate", "not_core_shell", "decorated_or_other", "needs_review"}
CORE, OUTER = (53, 57, 229), (193, 172, 0)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    temporary.replace(path)


def pairs_of(proposal):
    return [item for item in proposal["particles"] if item["core"]]


def proposal_from_task(package, task):
    """Load cached SAM proposal JSON or synthesize paired particles from task predictions (YOLO/SAM)."""
    image_id = task["data"]["image_id"]
    cached = Path(package) / "proposals" / f"{image_id}.json"
    if cached.exists():
        return read_json(cached)

    image = cv2.imread(str(Path(package) / "images" / f"{image_id}.png"))
    height, width = (image.shape[:2] if image is not None else (0, 0))
    preds = task.get("predictions") or []
    results = preds[0].get("result", []) if preds else []
    cores, outers = [], []
    for item in results:
        if item.get("type") != "polygonlabels":
            continue
        lbls = (item.get("value") or {}).get("polygonlabels") or []
        if not lbls:
            continue
        w = int(item.get("original_width") or width or 1)
        h = int(item.get("original_height") or height or 1)
        width, height = width or w, height or h
        pts = [[float(x) * w / 100.0, float(y) * h / 100.0] for x, y in (item.get("value") or {}).get("points") or []]
        if len(pts) < 3:
            continue
        arr = np.asarray(pts, dtype=float)
        entry = {"points": pts, "cx": float(arr[:, 0].mean()), "cy": float(arr[:, 1].mean()), "score": float(item.get("score") or 0.8)}
        if lbls[0] == "Au_core":
            cores.append(entry)
        elif lbls[0] == "SiO2_outer":
            outers.append(entry)

    used_cores = set()
    particles = []
    for outer in outers:
        arr = np.asarray(outer["points"], dtype=float)
        span = max(float(arr[:, 0].max() - arr[:, 0].min()), float(arr[:, 1].max() - arr[:, 1].min()), 10.0)
        best_idx, best_dist = None, None
        for idx, core in enumerate(cores):
            if idx in used_cores:
                continue
            dist = float(np.hypot(core["cx"] - outer["cx"], core["cy"] - outer["cy"]))
            if dist <= span * 0.55 and (best_dist is None or dist < best_dist):
                best_dist, best_idx = dist, idx
        core_pts = None
        score = outer["score"]
        if best_idx is not None:
            used_cores.add(best_idx)
            core_pts = cores[best_idx]["points"]
            score = min(score, cores[best_idx]["score"])
        particles.append({"outer": outer["points"], "core": core_pts, "score": round(score, 3)})
    return {"width": width, "height": height, "particles": particles}


def draw_pairs(image, pairs, scale):
    canvas = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for number, item in enumerate(pairs):
        for key, color in (("outer", OUTER), ("core", CORE)):
            cv2.polylines(canvas, [np.round(np.array(item[key]) * scale).astype(np.int32)], True, color, 2)
        x, y = (np.array(item["outer"]).min(0) * scale).astype(int)
        cv2.putText(canvas, str(number), (max(0, x), max(16, y + 4)), 0, 0.65, (0, 0, 0), 4)
        cv2.putText(canvas, str(number), (max(0, x), max(16, y + 4)), 0, 0.65, (0, 255, 255), 2)
    return canvas


def add_rulers(canvas, scale, step=100):
    """Ticks in original pixels, so the agent can give boxes for particles that were missed."""
    height, width = canvas.shape[:2]
    framed = cv2.copyMakeBorder(canvas, 18, 0, 34, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for value in range(0, int(width / scale), step):
        cv2.putText(framed, str(value), (34 + int(value * scale), 13), 0, 0.4, (0, 0, 0), 1)
        cv2.line(framed, (34 + int(value * scale), 15), (34 + int(value * scale), 22), (0, 0, 255), 1)
    for value in range(0, int(height / scale), step):
        cv2.putText(framed, str(value), (2, 22 + int(value * scale)), 0, 0.4, (0, 0, 0), 1)
        cv2.line(framed, (31, 18 + int(value * scale)), (38, 18 + int(value * scale)), (0, 0, 255), 1)
    return framed


def stack(images, columns):
    height = max(i.shape[0] for i in images)
    width = max(i.shape[1] for i in images)
    padded = [
        cv2.copyMakeBorder(i, 0, height - i.shape[0], 0, width - i.shape[1], cv2.BORDER_CONSTANT, value=(255,) * 3)
        for i in images
    ]
    while len(padded) % columns:
        padded.append(np.full((height, width, 3), 255, np.uint8))
    return np.vstack([np.hstack(padded[i : i + columns]) for i in range(0, len(padded), columns)])


def make_sheets(package, out):
    package, out = Path(package), Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    detailed, plain = [], []
    for task in read_json(package / "tasks.json"):
        image_id = task["data"]["image_id"]
        image = cv2.imread(str(package / "images" / f"{image_id}.png"))
        pairs = pairs_of(proposal_from_task(package, task))
        if pairs:
            scale = 760 / max(image.shape[:2])
            clean = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            views = [add_rulers(clean, scale), add_rulers(draw_pairs(image, pairs, scale), scale)]
            name = f"pares_{image_id}.png"
            cv2.imwrite(str(out / name), stack(views, 2))
            detailed.append({"sheet": name, "image_id": image_id, "pairs": len(pairs)})
        else:
            plain.append((image_id, image))
    grids = []
    for start in range(0, len(plain), 12):
        cells = []
        for image_id, image in plain[start : start + 12]:
            scale = 340 / max(image.shape[:2])
            cell = add_rulers(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale, 200)
            cell = cv2.copyMakeBorder(cell, 20, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(cell, image_id[-4:], (3, 15), 0, 0.5, (200, 0, 200), 1)
            cells.append(cell)
        name = f"sin_pares_{start // 12:02d}.png"
        cv2.imwrite(str(out / name), stack(cells, 4))
        grids.append({"sheet": name, "image_ids": [image_id for image_id, _ in plain[start : start + 12]]})
    write_json(out / "index.json", {"detailed": detailed, "grids": grids})
    return {"detailed": len(detailed), "grids": len(grids), "without_pairs": len(plain)}


def check_decisions(decisions, tasks, proposals):
    errors = []
    missing = set(tasks) - set(decisions)
    if missing:
        errors.append(f"{len(missing)} image(s) without a decision, e.g. {sorted(missing)[:3]}")
    for image_id, decision in decisions.items():
        if image_id not in tasks:
            errors.append(f"{image_id}: unknown image")
            continue
        count = len(pairs_of(proposals[image_id]))
        if decision.get("choice") not in CHOICES:
            errors.append(f"{image_id}: invalid choice {decision.get('choice')!r}")
        if any(not isinstance(n, int) or not 0 <= n < count for n in decision.get("keep", [])):
            errors.append(f"{image_id}: keep out of range (has {count} pairs)")
        wanted = bool(decision.get("keep") or decision.get("add"))
        if wanted != (decision.get("choice") == "core_shell_candidate"):
            errors.append(f"{image_id}: only core_shell_candidate images carry pairs, and they need at least one")
        for item in decision.get("add", []):
            (ox0, oy0, ox1, oy1), (cx0, cy0, cx1, cy1) = item["outer"], item["core"]
            if not (ox0 <= cx0 < cx1 <= ox1 and oy0 <= cy0 < cy1 <= oy1):
                errors.append(f"{image_id}: core box must lie inside the outer box")
    if errors:
        raise SystemExit("\n".join(errors))


def box_ellipse(box, shape):
    mask = np.zeros(shape, np.uint8)
    x0, y0, x1, y1 = box
    centre, axes = ((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0, y1 - y0)
    cv2.ellipse(mask, (centre, axes, 0), 1, -1)
    return mask.astype(bool)


def masks_from_boxes(predictor, shape, item):
    """SAM masks for a pair the agent located. Returns None when SAM does not confirm the boxes."""
    masks = {}
    for key in ("outer", "core"):
        box = np.array(item[key], float)
        mask, score, overlap = best_sam_mask(predictor, box, box_ellipse(box, shape))
        if overlap < 0.6 or score < 0.7:
            return None
        masks[key] = clean_instance_mask(mask, opening_fraction=DEFAULT_OPENING_FRACTION)
    masks["core"] &= masks["outer"]
    polygons = {key: mask_to_polygon(mask) for key, mask in masks.items()}
    if polygons["core"] is None or polygons["outer"] is None:
        return None
    return {**{key: value.tolist() for key, value in polygons.items()}, "score": 0.7}


def labels(pairs, choice, width, height):
    results = [{"from_name": "image_review", "to_name": "image", "type": "choices", "value": {"choices": [choice]}}]
    for item in pairs:
        results.append(ls_polygon(item["outer"], "SiO2_outer", width, height, item["score"]))
        results.append(ls_polygon(item["core"], "Au_core", width, height, item["score"]))
    return results


def pick_sample(decisions, accepted, rejected, seed):
    """Random sample from both sides: the rejected part is what reveals missed particles."""
    rng = random.Random(seed)
    groups = {True: [], False: []}
    for image_id in sorted(decisions):
        groups[decisions[image_id]["choice"] == "core_shell_candidate"].append(image_id)
    chosen = rng.sample(groups[True], min(accepted, len(groups[True])))
    chosen += rng.sample(groups[False], min(rejected, len(groups[False])))
    rng.shuffle(chosen)
    return chosen


def apply_decisions(args):
    package, qc = Path(args.package), Path(args.qc)
    if (qc / "result.json").exists() and not args.force:
        raise SystemExit(f"{qc / 'result.json'} holds human reviews; use --force to discard them.")
    tasks = {task["data"]["image_id"]: task for task in read_json(package / "tasks.json")}
    proposals = {image_id: proposal_from_task(package, task) for image_id, task in tasks.items()}
    decisions = {}
    for path in sorted(Path(args.decisions).glob("*.json")):
        for decision in read_json(path):
            if decision["image_id"] in decisions:
                raise SystemExit(f"{decision['image_id']} was decided twice")
            decisions[decision["image_id"]] = decision
    check_decisions(decisions, tasks, proposals)

    predictor, unconfirmed = None, []
    reviewed = {}
    for image_id, decision in decisions.items():
        proposal = proposals[image_id]
        pairs = [pairs_of(proposal)[n] for n in decision.get("keep", [])]
        if decision.get("add"):
            import torch

            predictor = predictor or load_sam(args.weights, args.threads)
            image = cv2.imread(str(package / "images" / f"{image_id}.png"))
            with torch.inference_mode():
                encode(predictor, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), EMBEDDINGS / f"{image_id}.npy")
                for item in decision["add"]:
                    pair = masks_from_boxes(predictor, image.shape[:2], item)
                    if pair is None:
                        unconfirmed.append(image_id)
                    else:
                        pairs.append(pair)
        choice = decision["choice"] if pairs or decision["choice"] != "core_shell_candidate" else "needs_review"
        decision["final_choice"], decision["final_pairs"] = choice, len(pairs)
        task = {key: value for key, value in tasks[image_id].items() if key != "predictions"}
        task["meta"] = {
            **task["meta"],
            "reviewed_by": "agent",
            "agent_note": decision.get("note", ""),
            "material": decision.get("material", "unknown"),
            **({"scale_hint_nm": decision["scale_hint_nm"]} if decision.get("scale_hint_nm") else {}),
        }
        reviewed[image_id] = (task, labels(pairs, choice, proposal["width"], proposal["height"]))

    final = {image_id: {"choice": item["final_choice"]} for image_id, item in decisions.items()}
    sample = pick_sample(final, args.accepted, args.rejected, args.seed)
    if qc.exists():
        shutil.rmtree(qc)
    (qc / "images").mkdir(parents=True)
    qc_tasks = []
    for image_id in sample:
        task, results = reviewed[image_id]
        shutil.copy2(package / "images" / f"{image_id}.png", qc / "images" / f"{image_id}.png")
        meta = {**task["meta"], "reviewed_by": "human"}
        qc_tasks.append({**task, "meta": meta, "predictions": [{"model_version": "agent_v1", "result": results}]})
    write_json(qc / "tasks.json", qc_tasks)
    automatic = [
        {**task, "annotations": [{"result": results}]} for key, (task, results) in reviewed.items() if key not in sample
    ]
    write_json(package / "result_agent.json", automatic)
    review_out = getattr(args, "review_out", "")
    if review_out:
        review_dir = Path(review_out)
        if (review_dir / "result.json").exists() and not args.force:
            raise SystemExit(f"{review_dir / 'result.json'} holds human reviews; use --force to replace it.")
        (review_dir / "images").mkdir(parents=True, exist_ok=True)
        order = {"core_shell_candidate": 0, "needs_review": 1, "decorated_or_other": 2, "not_core_shell": 3}
        ordered_ids = sorted(
            reviewed,
            key=lambda iid: (
                order.get(decisions[iid]["final_choice"], 9),
                -decisions[iid]["final_pairs"],
                iid,
            ),
        )
        review_tasks = []
        for image_id in ordered_ids:
            task, results = reviewed[image_id]
            shutil.copy2(package / "images" / f"{image_id}.png", review_dir / "images" / f"{image_id}.png")
            meta = {**task["meta"], "agent_prelabeled": True}
            review_tasks.append({**task, "meta": meta, "predictions": [{"model_version": "orchestrator_v1", "result": results}]})
        write_json(review_dir / "tasks.json", review_tasks)
        (review_dir / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
    counts = {choice: sum(1 for item in final.values() if item["choice"] == choice) for choice in sorted(CHOICES)}
    summary = {
        **counts,
        "pairs": sum(item["final_pairs"] for item in decisions.values()),
        "core_shell_confirmed_au_sio2": sum(
            1
            for item in decisions.values()
            if item["final_choice"] == "core_shell_candidate" and item.get("material") == "au_sio2"
        ),
        "boxes_not_confirmed_by_sam": len(unconfirmed),
        "human_sample": len(sample),
        "agent_labels": len(automatic),
    }
    write_json(package / "agent_summary.json", {**summary, "sample": sample, "seed": args.seed})
    return summary


def polygons_by_label(results, label):
    return [
        np.array(r["value"]["points"]) / 100
        for r in results
        if r["type"] == "polygonlabels" and r["value"]["polygonlabels"][0] == label
    ]


def iou(first, second, size=1000):
    masks = []
    for points in (first, second):
        mask = np.zeros((size, size), np.uint8)
        cv2.fillPoly(mask, [np.round(points * size).astype(np.int32)], 1)
        masks.append(mask.astype(bool))
    return (masks[0] & masks[1]).sum() / max(1, (masks[0] | masks[1]).sum())


def quality_report(qc):
    qc = Path(qc)
    agent = {t["data"]["image_id"]: t["predictions"][0]["result"] for t in read_json(qc / "tasks.json")}
    human = {t["data"]["image_id"]: t["annotations"][0]["result"] for t in read_json(qc / "result.json")}
    decided = {
        image_id: results
        for image_id, results in human.items()
        if next(r for r in results if r["type"] == "choices")["value"]["choices"][0] != "needs_review"
    }
    same, found, proposed, expected, overlaps = 0, 0, 0, 0, []
    for image_id, results in decided.items():
        is_core_shell = [
            next(r for r in side if r["type"] == "choices")["value"]["choices"][0] == "core_shell_candidate"
            for side in (agent[image_id], results)
        ]
        same += is_core_shell[0] == is_core_shell[1]
        for label in ("Au_core", "SiO2_outer"):
            truth = polygons_by_label(results, label) if is_core_shell[1] else []
            guesses = polygons_by_label(agent[image_id], label)
            proposed, expected = proposed + len(guesses), expected + len(truth)
            for guess in guesses:
                best = max(((iou(guess, t), n) for n, t in enumerate(truth)), default=(0, None))
                if best[0] >= 0.5:
                    found += 1
                    overlaps.append(best[0])
                    truth.pop(best[1])
    return {
        "reviewed": len(human),
        "sample": len(agent),
        "same_image_decision": round(same / max(1, len(decided)), 3),
        "mask_precision": round(found / proposed, 3) if proposed else None,
        "mask_recall": round(found / expected, 3) if expected else None,
        "mean_iou": round(float(np.mean(overlaps)), 3) if overlaps else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("sheets", "apply", "report"))
    parser.add_argument("--package", default=str(DEFAULT_OUT))
    parser.add_argument("--qc", default=str(DEFAULT_QC))
    parser.add_argument("--sheets", default=str(DEFAULT_OUT / "agent_sheets"))
    parser.add_argument("--decisions", default=str(DEFAULT_OUT / "agent_decisions"))
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--accepted", type=int, default=12, help="Core-shell images held out for a person.")
    parser.add_argument("--rejected", type=int, default=8, help="Rejected images held out for a person.")
    parser.add_argument("--review-out", default="", help="Optional review_proposals.py package with agent-curated predictions.")
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.command == "sheets":
        summary = make_sheets(args.package, args.sheets)
    elif args.command == "apply":
        summary = apply_decisions(args)
    else:
        summary = quality_report(args.qc)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
