"""Build a clean, disjoint 72-photo (36 DEV + 36 SEALED HOLDOUT) benchmark for
Subject / Group Member / Bystander classification and render blind contact sheets.

Strictly runs ONLY SCRFD-10G to propose candidate boxes [0, 1, ...] without running
any salience, depth, YOLO, or role classifiers. Excludes any image matching the 9
legacy scenes in score_group_roles.py or build/recognition-fixtures/.
"""
import hashlib
import io
import json
import math
import os
import random
import zipfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
OUT_JSON = BUILD / "eval" / "role_bench_samples.json"
SHEETS_DIR = BUILD / "eval" / "role_sheets"
SCRFD_PATH = ROOT / "app" / "src" / "main" / "flagship_assets" / "face_detection_scrfd_10g.onnx"

NON_PERSON_FG_IDS = {
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    7: "train",
    9: "boat",
    16: "bird",
    17: "cat",
    18: "dog",
    19: "horse",
    20: "sheep",
    21: "cow",
    59: "pizza",
    61: "cake",
    73: "laptop",
    88: "teddy bear",
}


def iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.float32)
    wh = np.maximum(0.0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]))
    inter = wh[:, 0] * wh[:, 1]
    area1 = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    area2 = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / np.maximum(1e-6, area1 + area2 - inter)


class ScrfdProposer:
    def __init__(self, model_path: Path):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def _run_size(self, image: Image.Image, size: int, min_score: float = 0.50):
        W, H = image.size
        scale = size / max(W, H)
        nw, nh = max(1, round(W * scale)), max(1, round(H * scale))
        ox, oy = (size - nw) // 2, (size - nh) // 2
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        frame[oy:oy + nh, ox:ox + nw] = np.asarray(
            image.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.uint8
        )
        arr = ((frame.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.sess.run(None, {self.inp: arr})
        # Outputs ordering for dynamic SCRFD:
        # [scores_8, scores_16, scores_32, boxes_8, boxes_16, boxes_32, kps_8, kps_16, kps_32]
        # or interleaved by anchor count. Match robustly by shape!
        by_n = {}
        for o in outs:
            by_n.setdefault(o.shape[0], {})[o.shape[1]] = o
        sx, sy = W / nw, H / nh
        raw = []
        for s in (8, 16, 32):
            cg = size // s
            n_anchors = cg * cg * 2
            d = by_n[n_anchors]
            sc = d[1][:, 0]
            bb = d[4]
            kp = d[10]
            idxs = np.flatnonzero(sc >= min_score)
            for idx in idxs:
                cell = int(idx) // 2
                ax, ay = (cell % cg) * s, (cell // cg) * s
                l = max(0.0, min(float(W), (ax - float(bb[idx, 0]) * s - ox) * sx))
                t = max(0.0, min(float(H), (ay - float(bb[idx, 1]) * s - oy) * sy))
                r = max(0.0, min(float(W), (ax + float(bb[idx, 2]) * s - ox) * sx))
                b = max(0.0, min(float(H), (ay + float(bb[idx, 3]) * s - oy) * sy))
                if r - l < 4.0 or b - t < 4.0:
                    continue
                k = kp[idx].reshape(5, 2)
                pts = [
                    [float((ax + float(k[j, 0]) * s - ox) * sx), float((ay + float(k[j, 1]) * s - oy) * sy)]
                    for j in range(5)
                ]
                re, le, nose, rm, lm = pts
                dx, dy = le[0] - re[0], le[1] - re[1]
                span = max(1.0, math.hypot(dx, dy))
                yaw_norm = ((nose[0] - 0.5 * (le[0] + re[0])) * dx + (nose[1] - 0.5 * (le[1] + re[1])) * dy) / (span * span)
                euler_y = max(-65.0, min(65.0, yaw_norm * 96.0))
                roll = math.degrees(math.atan2(dy, dx))
                raw.append(dict(
                    score=float(sc[idx]),
                    box=[l, t, r, b],
                    pts=pts,
                    euler_y=float(euler_y),
                    roll=float(roll),
                ))
        raw.sort(key=lambda x: -x["score"])
        kept = []
        for f in raw:
            b = np.asarray(f["box"], dtype=np.float32)
            if kept and float(iou(b, np.asarray([k["box"] for k in kept], dtype=np.float32)).max()) >= 0.40:
                continue
            kept.append(f)
        return kept

    def detect(self, image: Image.Image):
        W, H = image.size
        primary = self._run_size(image, 640, min_score=0.50)
        # Guarded 960px group detail pass matching ScrfdFaceDetector / benchmark_group_detail
        detail = self._run_size(image, 960, min_score=0.50)
        primary_boxes = np.asarray([k["box"] for k in primary], dtype=np.float32).reshape(-1, 4)
        extra = []
        for cand in detail:
            b = np.asarray(cand["box"], dtype=np.float32)
            bw = b[2] - b[0]
            if bw >= W * 0.12:
                continue
            if len(primary_boxes) > 0 and float(iou(b, primary_boxes).max()) >= 0.30:
                continue
            bh = b[3] - b[1]
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            centers = [
                0.5 * (p["box"][0] + p["box"][2])
                for p in primary
                if p["score"] >= 0.62
                and 0.55 * bh <= (p["box"][3] - p["box"][1]) <= 1.85 * bh
                and abs(0.5 * (p["box"][0] + p["box"][2]) - cx) <= 0.25 * W
                and abs(0.5 * (p["box"][1] + p["box"][3]) - cy) <= 0.15 * H
            ]
            near_grp = len(centers) >= 2
            interior = near_grp and (min(centers) < cx < max(centers))
            if (cand["score"] >= 0.62 and near_grp) or (cand["score"] >= 0.50 and interior):
                cand["from_detail"] = True
                extra.append(cand)
        merged = primary + extra
        # Final NMS and cap at 25
        merged.sort(key=lambda x: -x["score"])
        final = []
        for f in merged:
            b = np.asarray(f["box"], dtype=np.float32)
            if final and float(iou(b, np.asarray([k["box"] for k in final], dtype=np.float32)).max()) >= 0.40:
                continue
            final.append(f)
            if len(final) >= 25:
                break
        # Order deterministically left-to-right, top-to-bottom for clean visual labeling
        final.sort(key=lambda f: (round(0.5 * (f["box"][1] + f["box"][3]) / max(1, H) * 8), 0.5 * (f["box"][0] + f["box"][2])))
        for idx, f in enumerate(final):
            l, t, r, b = f["box"]
            f["idx"] = idx
            f["norm_box"] = [l / W, t / H, r / W, b / H]
            f.setdefault("from_detail", False)
        return final


def load_exclusions():
    excluded_hashes = set()
    excluded_names = set()
    # Exclude existing recognition fixtures
    fix_dir = BUILD / "recognition-fixtures"
    if fix_dir.exists():
        for p in fix_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                excluded_hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
                excluded_names.add(p.name)
    # Exclude legacy 9 scenes in score_group_roles.py (seed 261213, limit 24, indices 1,5,7,9,10,15,17,18,19)
    import sys
    sys.path.insert(0, str((ROOT / "tools").resolve()))
    from benchmark_face_detection import annotations
    records = list(annotations(BUILD))
    small = [r for r in records if 2 <= len(r[1]) <= 6]
    crowded = [r for r in records if 7 <= len(r[1]) <= 24]
    rng = random.Random(261213)
    rng.shuffle(small)
    rng.shuffle(crowded)
    grp_records = [r for pair in zip(small, crowded) for r in pair]
    for idx in (1, 5, 7, 9, 10, 15, 17, 18, 19):
        if idx < len(grp_records):
            excluded_names.add(grp_records[idx][0])
    # Also exclude seed 614037 & 614039 samples from recognition_holdout.py
    for h_seed in (614037, 614039):
        recs = [(p, b, ign) for p, b, ign in records
                if ("--Group/" in p or "--Family_Group/" in p) and 2 <= len(b) <= 14
                and np.min(b[:, 2:] - b[:, :2]) >= 26]
        for p, _, _ in random.Random(h_seed).sample(recs, 12):
            excluded_names.add(p)
    return excluded_hashes, excluded_names


def load_wider_annotations():
    import sys
    sys.path.insert(0, str((ROOT / "tools").resolve()))
    from benchmark_face_detection import annotations
    return list(annotations(BUILD))


def main():
    rng = random.Random(20261214)
    excluded_hashes, excluded_names = load_exclusions()
    proposer = ScrfdProposer(SCRFD_PATH)
    wider_recs = load_wider_annotations()

    category_specs = {
        "posed_group": ("wider", ("20--Family_Group/", "12--Group/"), (4, 18)),
        "ceremony_dining": ("wider", ("17--Ceremony/", "16--Award_Ceremony/", "50--Celebration_Or_Party/", "31--Waiter_Waitress/"), (3, 16)),
        "portrait_with_crowd": ("wider", ("0--Parade/", "13--Interview/", "9--Press_Conference/", "52--Photographers/"), (2, 14)),
        "sports_team_action": ("wider", ("37--Soccer/", "35--Basketball/", "55--Sports_Coach_Trainer/"), (3, 16)),
        "wide_crowd_event": ("wider", ("2--Demonstration/", "18--Concerts/", "10--People_Marching/", "3--Riot/"), (5, 24)),
    }

    samples = []
    used_sha = set(excluded_hashes)
    used_paths = set(excluded_names)

    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz:
        for cat, (_, prefixes, (min_f, max_f)) in category_specs.items():
            pool = [
                (name, boxes, ignored)
                for name, boxes, ignored in wider_recs
                if name.startswith(prefixes) and name not in used_paths
            ]
            rng.shuffle(pool)
            chosen = []
            for name, boxes, ignored in pool:
                if len(chosen) >= 12:
                    break
                raw_bytes = wz.read("WIDER_val/images/" + name)
                sha = hashlib.sha256(raw_bytes).hexdigest()
                if sha in used_sha:
                    continue
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                W, H = im.size
                if min(W, H) < 320:
                    continue
                dets = proposer.detect(im)
                if not (min_f <= len(dets) <= max_f):
                    continue
                rel_ws = [(d["box"][2] - d["box"][0]) / W for d in dets]
                if cat == "portrait_with_crowd":
                    if max(rel_ws) < 0.060 or min(rel_ws) > max(rel_ws) * 0.65:
                        continue
                used_sha.add(sha)
                used_paths.add(name)
                chosen.append(dict(
                    source_dataset="WIDER_val",
                    source_path=name,
                    category=cat,
                    sha256=sha,
                    width=W,
                    height=H,
                    faces=dets,
                ))
            assert len(chosen) == 12, f"Expected 12 for {cat}, got {len(chosen)}"
            for idx, item in enumerate(chosen):
                item["split"] = "dev" if idx < 6 else "holdout"
            samples.extend(chosen)
            print(f"Sampled {cat}: {len(chosen)} photos (faces: {[len(c['faces']) for c in chosen]})")

    # 6th category: non_face_subject from COCO val2017
    with zipfile.ZipFile(BUILD / "coco-instances.zip") as cz_ann:
        coco_ds = json.loads(cz_ann.read("annotations/instances_val2017.json"))
    by_img = {}
    for a in coco_ds["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    coco_pool = []
    for im_info in coco_ds["images"]:
        fname = im_info["file_name"]
        if fname in used_paths:
            continue
        anns = by_img.get(im_info["id"], [])
        img_area = float(im_info["width"] * im_info["height"])
        has_big_fg_obj = any(
            (not a.get("iscrowd")) and (a["category_id"] in NON_PERSON_FG_IDS) and (a["area"] >= 0.10 * img_area)
            for a in anns
        )
        has_person = any(a["category_id"] == 1 for a in anns)
        if has_big_fg_obj and has_person and min(im_info["width"], im_info["height"]) >= 320:
            coco_pool.append(im_info)
    rng.shuffle(coco_pool)
    coco_chosen = []
    with zipfile.ZipFile(BUILD / "coco-val.zip") as cvz:
        for im_info in coco_pool:
            if len(coco_chosen) >= 12:
                break
            fname = im_info["file_name"]
            raw_bytes = cvz.read("val2017/" + fname)
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if sha in used_sha:
                continue
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            W, H = im.size
            dets = proposer.detect(im)
            if not (1 <= len(dets) <= 8):
                continue
            used_sha.add(sha)
            used_paths.add(fname)
            coco_chosen.append(dict(
                source_dataset="coco_val2017",
                source_path=fname,
                category="non_face_subject",
                sha256=sha,
                width=W,
                height=H,
                faces=dets,
            ))
    assert len(coco_chosen) == 12, f"Expected 12 for non_face_subject, got {len(coco_chosen)}"
    for idx, item in enumerate(coco_chosen):
        item["split"] = "dev" if idx < 6 else "holdout"
    samples.extend(coco_chosen)
    print(f"Sampled non_face_subject: {len(coco_chosen)} photos (faces: {[len(c['faces']) for c in coco_chosen]})")

    # Assign stable photo IDs, and create a BLIND display permutation for contact sheets
    for i, s in enumerate(samples):
        s["photo_id"] = f"P{i:02d}"

    sheet_order = list(range(len(samples)))
    random.Random(998877).shuffle(sheet_order)  # Blinds dev vs holdout during visual inspection!
    for render_idx, sample_idx in enumerate(sheet_order):
        samples[sample_idx]["sheet_order"] = render_idx

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in SHEETS_DIR.glob("sheet_*.jpg"):
        old_f.unlink()

    palette = [
        (255, 65, 54), (46, 204, 64), (0, 116, 217), (255, 133, 27),
        (177, 13, 201), (255, 220, 0), (57, 204, 204), (240, 18, 190),
    ]
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cvz:
        tiles = []
        for s_idx in sheet_order:
            s = samples[s_idx]
            if s["source_dataset"] == "WIDER_val":
                raw = wz.read("WIDER_val/images/" + s["source_path"])
            else:
                raw = cvz.read("val2017/" + s["source_path"])
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            # Resize tile into 900x660 canvas preserving aspect ratio
            tw, th = 900, 660
            head_h = 34
            cw, ch = tw, th - head_h
            sc = min(cw / im.width, ch / im.height)
            rw, rh = max(1, round(im.width * sc)), max(1, round(im.height * sc))
            ox, oy = (cw - rw) // 2, head_h + (ch - rh) // 2
            canvas = Image.new("RGB", (tw, th), (24, 24, 28))
            canvas.paste(im.resize((rw, rh), Image.Resampling.BILINEAR), (ox, oy))
            draw = ImageDraw.Draw(canvas)
            draw.text((10, 8), f"{s['photo_id']} | {s['category']} | {len(s['faces'])} faces | {Path(s['source_path']).name[:32]}", fill=(235, 235, 240))
            for f in s["faces"]:
                l, t, r, b = f["norm_box"]
                x0, y0 = ox + l * rw, oy + t * rh
                x1, y1 = ox + r * rw, oy + b * rh
                col = palette[f["idx"] % len(palette)]
                draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
                lbl = str(f["idx"])
                lx, ly = max(0, int(x0)), max(head_h, int(y0) - 14)
                draw.rectangle([lx, ly, lx + 8 * len(lbl) + 6, ly + 13], fill=col)
                draw.text((lx + 3, ly + 1), lbl, fill=(0, 0, 0))
            tiles.append(canvas)

        for sheet_i in range(0, len(tiles), 4):
            sheet = Image.new("RGB", (1800, 1320), (12, 12, 14))
            for k in range(4):
                if sheet_i + k < len(tiles):
                    gx, gy = (k % 2) * 900, (k // 2) * 660
                    sheet.paste(tiles[sheet_i + k], (gx, gy))
            sheet_path = SHEETS_DIR / f"sheet_{sheet_i // 4:02d}.jpg"
            sheet.save(sheet_path, quality=92)

    OUT_JSON.write_text(json.dumps(samples, indent=2), encoding="utf8")
    total_faces = sum(len(s["faces"]) for s in samples)
    print(f"Saved {len(samples)} photos ({total_faces} faces) to {OUT_JSON}")
    print(f"Rendered {len(list(SHEETS_DIR.glob('sheet_*.jpg')))} blind contact sheets to {SHEETS_DIR}")


if __name__ == "__main__":
    main()
