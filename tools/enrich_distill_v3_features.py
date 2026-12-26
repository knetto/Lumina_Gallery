#!/usr/bin/env python3
"""
Enriches `build/eval/distilled_role_v3_features.json` with the 6 high-AUC FREE live Pass-1
signals missing from v3 features (WITHOUT running SigLIP crop `role_margin`, keeping strict
1:1 parity with Kotlin Pass-1!):
  - `scrfd_score` (copied directly from `distilled_role_v3_samples.json`)
  - `matched_person_area`
  - `matched_person_body_saliency`
  - `saliency_connected_to_anchor`
  - `face_only_depth`
  - `torso_only_saliency`
  - `matched_person_box` (for 12-d Graphormer contact/occlusion edge features)
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
ASSETS = ROOT / "app" / "src" / "main" / "assets"
FLAGSHIP = ROOT / "app" / "src" / "main" / "flagship_assets"
OUT_SAMPLES = BUILD / "eval" / "distilled_role_v3_samples.json"
OUT_FEATURES = BUILD / "eval" / "distilled_role_v3_features.json"

sys.path.insert(0, str((ROOT / "tools").resolve()))
from extract_rich_role_features_v2 import make_ort, sigmoid
from extract_role_features import match_face_to_yolo, rect_mean, score_depth, score_saliency_features


def run_u2netp_mask(sal_sess, sal_inp, img: Image.Image):
    rs = img.resize((320, 320), Image.Resampling.BILINEAR)
    arr = np.asarray(rs, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
    raw = np.squeeze(sal_sess.run(None, {sal_inp: inp})[0]).astype(np.float32)
    if raw.min() < -0.05 or raw.max() > 1.05:
        raw = sigmoid(raw)
    mn, mx = float(raw.min()), float(raw.max())
    if mx < 0.28 or (mx - mn) < 0.12:
        norm = np.zeros_like(raw)
    else:
        norm = np.clip((raw - mn) / max(1e-6, mx - mn), 0.0, 1.0)
    cov = float((norm >= 0.50).mean())
    has_no_fg = cov < 0.015 or mx < 0.28
    return norm, has_no_fg


def run_depth_map(dep_sess, dep_inp, img: Image.Image):
    rs = img.resize((252, 252), Image.Resampling.BILINEAR)
    arr = np.asarray(rs, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
    raw = np.squeeze(dep_sess.run(None, {dep_inp: inp})[0]).astype(np.float32)
    p2, p98 = float(np.percentile(raw, 2)), float(np.percentile(raw, 98))
    return np.clip((raw - p2) / max(1e-5, p98 - p2), 0.0, 1.0).astype(np.float32)


def run_yolo_persons(yolo, y_in, y_box, y_scr, img: Image.Image):
    W, H = img.size
    size = int(y_in["shape"][1])
    scale = size / max(W, H)
    dw, dh = max(1, round(W * scale)), max(1, round(H * scale))
    ox, oy = (size - dw) // 2, (size - dh) // 2
    frame = np.full((size, size, 3), 114, dtype=np.uint8)
    frame[oy : oy + dh, ox : ox + dw] = np.asarray(img.resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.uint8)
    yolo.set_tensor(y_in["index"], frame[None])
    yolo.invoke()

    def dq(det):
        q = yolo.get_tensor(det["index"])[0]
        s, z = det["quantization"]
        return (q.astype(np.float32) - z) * s if s > 0 else q.astype(np.float32)

    boxes_f = dq(y_box)
    scores_f = dq(y_scr)
    if boxes_f.max() > 2.0:
        boxes_f /= float(size)
    cands = []
    for a in np.flatnonzero(scores_f[0] >= 0.24):
        cx, cy, bw, bh = boxes_f[:, int(a)]
        if bw < 0.02 or bh < 0.02:
            continue
        l = max(0.0, min(1.0, ((cx - bw * 0.5) * size - ox) / dw))
        t = max(0.0, min(1.0, ((cy - bh * 0.5) * size - oy) / dh))
        r = max(0.0, min(1.0, ((cx + bw * 0.5) * size - ox) / dw))
        b = max(0.0, min(1.0, ((cy + bh * 0.5) * size - oy) / dh))
        if (r - l) < 0.03 or (b - t) < 0.03 or (r - l) * (b - t) < 0.001:
            continue
        cands.append((float(scores_f[0, int(a)]), [l, t, r, b]))
    cands.sort(key=lambda x: -x[0])
    kept = []
    for sc, bx in cands:
        dup = False
        for _, kb in kept:
            ix = max(0.0, min(bx[2], kb[2]) - max(bx[0], kb[0]))
            iy = max(0.0, min(bx[3], kb[3]) - max(bx[1], kb[1]))
            inter = ix * iy
            a1 = (bx[2] - bx[0]) * (bx[3] - bx[1])
            a2 = (kb[2] - kb[0]) * (kb[3] - kb[1])
            if inter / max(1e-6, a1 + a2 - inter) >= 0.50:
                dup = True
                break
        if not dup:
            kept.append((sc, bx))
            if len(kept) >= 24:
                break
    return kept


def load_image(p: dict, wz, cz) -> Image.Image:
    if p["source_dataset"] == "WIDER_val":
        return Image.open(io.BytesIO(wz.read("WIDER_val/images/" + p["source_path"]))).convert("RGB")
    if p["source_dataset"] == "coco_val2017":
        return Image.open(io.BytesIO(cz.read("val2017/" + p["source_path"]))).convert("RGB")
    return Image.open(p["source_path"]).convert("RGB")


def main():
    samples = json.loads(OUT_SAMPLES.read_text(encoding="utf-8"))
    sample_by_id = {p["photo_id"]: p for p in samples}
    feat_doc = json.loads(OUT_FEATURES.read_text(encoding="utf-8"))
    photos = feat_doc["photos"]

    sal_sess = make_ort(ASSETS / "subject_saliency_u2netp.onnx", 6)
    sal_inp = sal_sess.get_inputs()[0].name
    dep_sess = make_ort(FLAGSHIP / "depth_anything_v2_vits_int8.onnx", 6)
    dep_inp = dep_sess.get_inputs()[0].name
    yolo = Interpreter(model_path=str(FLAGSHIP / "yolo11m-seg-int8.tflite"), num_threads=6)
    yolo.allocate_tensors()
    y_in = yolo.get_input_details()[0]
    y_box = y_scr = None
    for od in yolo.get_output_details():
        sh = tuple(od["shape"])
        if len(sh) == 3 and sh[1] == 4:
            y_box = od
        elif len(sh) == 3 and sh[1] >= 80:
            y_scr = od

    t0 = time.perf_counter()
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        for idx, p in enumerate(photos):
            pid = p["photo_id"]
            sp = sample_by_id.get(pid)
            img = load_image(p, wz, cz)
            W, H = img.size
            sal_mask, has_no_fg = run_u2netp_mask(sal_sess, sal_inp, img)
            dmap = run_depth_map(dep_sess, dep_inp, img)
            persons = run_yolo_persons(yolo, y_in, y_box, y_scr, img)
            norm_boxes = [f["norm_box"] for f in p["faces"]]
            sal_feats = score_saliency_features(sal_mask, has_no_fg, norm_boxes)
            for i, f in enumerate(p["faces"]):
                nb = f["norm_box"]
                if sp and i < len(sp["faces"]):
                    f["scrfd_score"] = float(sp["faces"][i].get("score", 0.0))
                elif "scrfd_score" not in f:
                    f["scrfd_score"] = 0.0
                f["min_side_px"] = float(min((nb[2] - nb[0]) * W, (nb[3] - nb[1]) * H))
                _, face_only_depth = score_depth(dmap, nb)
                _, _, matched_p_area, mpb = match_face_to_yolo(nb, persons)
                body_sal = 0.0 if (has_no_fg or mpb is None) else rect_mean(sal_mask, *mpb)
                f["matched_person_area"] = round(float(matched_p_area), 5)
                f["matched_person_body_saliency"] = round(float(body_sal), 5)
                f["saliency_connected_to_anchor"] = bool(sal_feats[i]["sal_conn"])
                f["face_only_depth"] = round(float(face_only_depth), 5)
                f["torso_only_saliency"] = round(float(sal_feats[i]["torso_sal"]), 5)
                f["matched_person_box"] = [round(float(v), 5) for v in mpb] if mpb is not None else None
            if (idx + 1) % 50 == 0 or (idx + 1) == len(photos):
                print(f"[enrich_v3] {idx + 1}/{len(photos)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Also ensure DEV and V2 carry `matched_person_box`? Wait — in DEV/V2 we can derive it or run fast YOLO if missing!
    OUT_FEATURES.write_text(json.dumps(feat_doc), encoding="utf-8")
    print(f"Saved enriched {OUT_FEATURES} ({len(photos)} photos).")


if __name__ == "__main__":
    main()
