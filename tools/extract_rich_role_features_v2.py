#!/usr/bin/env python3
"""
Rich Multimodal v2 Feature Extractor (exact Kotlin parity for Clusters 1 + 2):
  - SigLIP 2 16x16 spatial patch RoI (`patch_role_margin`, `patch_scene_contrast`) + 6-way scene probs
  - YOLO11m-seg person mask + 21 foreground non-person COCO objects (`dominant_fg_obj_area/depth`)
  - Mask-clipped & object-mask-excluded U2-Net-P saliency (`ai_sal`, `face_only_sal`, `sal_local_contrast`)
  - Depth Anything V2 inverse depth + `estimate_optical_focus_plane` (`z_focus`, `focus_confidence`, `depth_offset_from_focus`)
  - MobileOne-S0 Gaze (`camera_eye_contact`, `gaze_confidence`, `mutual_or_focal_gaze`)
  - MoveNet 17-keypoint upper body (`torso_engagement`, `arms_engaged`)

Modes:
  --mode enrich   Enrich existing `role_bench_features.json` (DEV) and `role_v2_features.json` (LOCKED V2).
                  NEVER touches or inspects labels/splits!
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
ASSETS = ROOT / "app" / "src" / "main" / "assets"
FLAGSHIP = ROOT / "app" / "src" / "main" / "flagship_assets"

sys.path.insert(0, str((ROOT / "tools").resolve()))
from extract_role_features import (
    GROUP_ROLE_NEGATIVE_PROMPTS,
    GROUP_ROLE_POSITIVE_PROMPTS,
    SCENE_6WAY_PROMPTS,
    GemmaSentencePieceTokenizer,
    match_face_to_yolo,
)

FG_OBJECT_CLASSES = {
    2, 3, 4, 5, 6, 7, 8, 13, 24, 25, 30, 31, 36, 37, 53, 55, 57, 58, 60, 62, 63,
}
SCENE_KEYS = [
    "scenePosedGroup",
    "sceneCandidGroup",
    "scenePortraitFg",
    "sceneIncidentalScenic",
    "sceneDenseCrowd",
    "scenePrintedDepiction",
]


def make_ort(path: Path, threads: int = 6):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def l2norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(1e-8, n)).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -12.0, 12.0)))


def estimate_optical_focus_plane(depth_map: np.ndarray, img: Image.Image) -> tuple[float, float]:
    """Exact parity with DepthSubjectScorer.estimateOpticalFocusPlane (32x32 luma grid)."""
    dh, dw = depth_map.shape
    gw, gh = 32, 32
    gray = np.asarray(img.convert("L").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32)
    tile_w, tile_h = max(2, gw // 8), max(2, gh // 8)
    tiles_x, tiles_y = gw // tile_w, gh // tile_h
    tile_sharp, tile_depth = [], []
    for ty in range(tiles_y):
        y0, y1 = max(1, ty * tile_h), min(gh - 1, (ty + 1) * tile_h)
        if y1 <= y0:
            continue
        for tx in range(tiles_x):
            x0, x1 = max(1, tx * tile_w), min(gw - 1, (tx + 1) * tile_w)
            if x1 <= x0:
                continue
            patch = gray[y0:y1, x0:x1]
            lap = np.abs(
                4.0 * patch
                - gray[y0:y1, x0 - 1 : x1 - 1]
                - gray[y0:y1, x0 + 1 : x1 + 1]
                - gray[y0 - 1 : y1 - 1, x0:x1]
                - gray[y0 + 1 : y1 + 1, x0:x1]
            )
            dy0, dy1 = max(0, int(y0 * dh / gh)), min(dh, max(1, int(y1 * dh / gh)))
            dx0, dx1 = max(0, int(x0 * dw / gw)), min(dw, max(1, int(x1 * dw / gw)))
            d_patch = depth_map[dy0:dy1, dx0:dx1]
            if d_patch.size == 0:
                continue
            tile_sharp.append(float(lap.mean()))
            tile_depth.append(float(d_patch.mean()))
    if len(tile_sharp) < 4:
        return -1.0, 0.0
    ts = np.asarray(tile_sharp, dtype=np.float32)
    td = np.asarray(tile_depth, dtype=np.float32)
    order = np.argsort(-ts)
    max_s = float(ts[order[0]])
    if max_s < 2.0:
        return -1.0, 0.0
    top_k = max(2, min(12, len(order) // 4))
    top_idx = order[:top_k]
    wt = np.maximum(0.0, ts[top_idx])
    w_sum = float(wt.sum())
    if w_sum <= 1e-6:
        return -1.0, 0.0
    z_focus = float(np.clip((wt * td[top_idx]).sum() / w_sum, 0.0, 1.0))
    std_top = float(np.sqrt(np.mean((td[top_idx] - z_focus) ** 2)))
    concentration = float(np.clip(1.0 - std_top / 0.28, 0.0, 1.0))
    off_mask = np.abs(td - z_focus) >= 0.22
    if int(off_mask.sum()) >= 3:
        top_mean = float(wt.mean())
        off_mean = float(ts[off_mask].mean())
        drop = (top_mean - off_mean) / max(1.0, top_mean)
        sharp_conf = float(np.clip((drop - 0.15) / 0.55, 0.0, 1.0))
    else:
        sharp_conf = concentration * 0.4
    conf = float(np.clip(0.55 * concentration + 0.45 * sharp_conf, 0.0, 1.0))
    return z_focus, conf


def compute_face_sharpness_and_edge(img: Image.Image, norm_box) -> tuple[float, float]:
    W, H = img.size
    l, t, r, b = norm_box
    x0, y0 = max(0, int(l * W)), max(0, int(t * H))
    x1, y1 = min(W, max(x0 + 4, int(r * W))), min(H, max(y0 + 4, int(b * H)))
    crop = img.crop((x0, y0, x1, y1)).convert("L")
    if max(crop.size) > 96:
        crop = crop.resize((64, 64), Image.Resampling.BILINEAR)
    g = np.asarray(crop, dtype=np.float32)
    if g.shape[0] < 4 or g.shape[1] < 4:
        return 10.0, 10.0
    lap = (
        4.0 * g[1:-1, 1:-1]
        - g[1:-1, :-2]
        - g[1:-1, 2:]
        - g[:-2, 1:-1]
        - g[2:, 1:-1]
    )
    sharp = float(np.std(lap))
    gx = g[:, 1:] - g[:, :-1]
    gy = g[1:, :] - g[:-1, :]
    edge = float(0.5 * (np.percentile(np.abs(gx), 90) + np.percentile(np.abs(gy), 90)))
    return sharp, edge


def decode_gaze_angle_and_conf(logits: np.ndarray) -> tuple[float, float]:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    s = float(e.sum())
    if s <= 0.0:
        return float("nan"), 0.0
    p = e / s
    angle = float(np.sum(p * np.arange(len(p))) * 4.0 - 180.0)
    ent = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
    conf = float(np.clip(1.0 - ent / math.log(max(2, len(p))), 0.0, 1.0))
    return angle, conf


def score_camera_eye_contact(gaze_yaw: float, gaze_pitch: float, cx: float, cy: float, abs_head_yaw: float) -> float:
    if not (math.isfinite(gaze_yaw) and math.isfinite(gaze_pitch)):
        return -1.0
    tx = (cx - 0.5) * 36.0
    ty = (cy - 0.5) * 24.0
    ang = math.hypot(gaze_yaw - tx, (gaze_pitch - ty) * 1.15)
    sc = float(math.exp(-((ang / 28.0) ** 2)))
    if math.isfinite(abs_head_yaw) and abs_head_yaw >= 36.0:
        if abs_head_yaw >= 55.0:
            cap = 0.14
        elif abs_head_yaw >= 45.0:
            cap = 0.14 + ((55.0 - abs_head_yaw) / 10.0) * 0.24
        else:
            cap = 0.38 + ((45.0 - abs_head_yaw) / 9.0) * 0.62
        sc = min(sc, cap)
    return float(np.clip(sc, 0.0, 1.0))


def compute_mutual_or_focal_gaze(idx: int, nb, gaze_yaw: float, gaze_conf: float, all_boxes, in_fg_flags, obj_boxes) -> float:
    if not math.isfinite(gaze_yaw) or abs(gaze_yaw) < 8.0:
        return 0.0
    cw = (0.4 + 0.6 * gaze_conf) if 0.0 <= gaze_conf <= 1.0 else 0.75
    dir_x = -math.sin(math.radians(gaze_yaw))
    cx, cy = 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])
    best = 0.0
    for j, pb in enumerate(all_boxes):
        if j == idx:
            continue
        dx = 0.5 * (pb[0] + pb[2]) - cx
        dy = 0.5 * (pb[1] + pb[3]) - cy
        dist = math.hypot(dx, dy)
        if dist < 0.03 or dist > 0.75 or dx * dir_x <= 0.0:
            continue
        align = abs(dx) / dist
        hgap = abs(dy) / dist
        ray = float(np.clip(align * (1.0 - hgap * 0.55), 0.0, 1.0))
        p_bonus = 1.0 if in_fg_flags[j] else 0.6
        best = max(best, ray * p_bonus * cw)
    for ob in obj_boxes:
        dx = 0.5 * (ob[0] + ob[2]) - cx
        dy = 0.5 * (ob[1] + ob[3]) - cy
        dist = math.hypot(dx, dy)
        if dist < 0.04 or dist > 0.80 or dx * dir_x <= 0.0:
            continue
        align = abs(dx) / dist
        best = max(best, float(np.clip(align * 0.80 * cw, 0.0, 1.0)))
    return float(np.clip(best, 0.0, 1.0))


def score_movenet_full(kp_img: np.ndarray, nb) -> tuple[float, float]:
    """kp_img: [17, 3] (x, y, conf) in full-image [0..1]. Returns (torso_engagement, arms_engaged)."""
    ls, rs = kp_img[5], kp_img[6]
    fw = max(1e-4, nb[2] - nb[0])
    fh = max(1e-4, nb[3] - nb[1])
    fcx, fcy = 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3])
    sh_conf = float(np.clip(min(ls[2], rs[2]), 0.0, 1.0))
    signed_span = float((ls[0] - rs[0]) / fw)
    sh_below = 0.5 * (ls[1] + rs[1]) > fcy
    sh_off = abs(0.5 * (ls[0] + rs[0]) - fcx) / fw
    vis = float(np.clip((sh_conf - 0.12) / 0.40, 0.0, 1.0))
    if not sh_below or sh_off > 1.8:
        vis *= 0.35
    if sh_conf < 0.32:
        orient = 0.70
    elif signed_span >= 1.15:
        orient = 1.0
    elif signed_span >= 0.20:
        orient = 0.45 + 0.55 * ((signed_span - 0.20) / 0.95)
    else:
        orient = 0.25
    torso_eng = float(np.clip(vis * orient, 0.0, 1.0))

    sh_y = 0.5 * (ls[1] + rs[1])
    lh, rh = kp_img[11], kp_img[12]
    torso_ref_y = 0.5 * (lh[1] + rh[1]) if (lh[2] >= 0.2 and rh[2] >= 0.2) else sh_y + fh * 2.5
    arm_thresh_y = sh_y + 0.35 * max(fh * 0.6, torso_ref_y - sh_y)
    best_arm = 0.0
    for idx in (7, 8, 9, 10):
        pt = kp_img[idx]
        c = float(np.clip(pt[2], 0.0, 1.0))
        if c < 0.22:
            continue
        is_wrist = idx in (9, 10)
        lift = float(np.clip((arm_thresh_y - pt[1]) / (fh * 1.6), 0.0, 1.0))
        sc = lift * c * (1.0 if is_wrist else 0.72)
        if sc > best_arm:
            best_arm = sc
    return torso_eng, float(np.clip(best_arm, 0.0, 1.0))


class RichFeatureExtractor:
    def __init__(self, threads: int = 6):
        self.u2_sess = make_ort(ASSETS / "subject_saliency_u2netp.onnx", threads=threads)
        self.depth_sess = make_ort(FLAGSHIP / "depth_anything_v2_vits_int8.onnx", threads=threads)
        self.sig_vis = make_ort(FLAGSHIP / "siglip2_base_256_vision_int8.onnx", threads=threads)
        self.sig_txt = make_ort(FLAGSHIP / "siglip2_base_256_text_int8.onnx", threads=threads)
        self.gaze_sess = make_ort(ASSETS / "face_gaze_mobileone_s0_fp16.onnx", threads=threads)
        glint_path = BUILD / "eval" / "models" / "glintr100.onnx"
        self.glint_sess = make_ort(glint_path, threads=threads) if glint_path.exists() else None
        self.glint_inp = self.glint_sess.get_inputs()[0].name if self.glint_sess is not None else None
        self.tokenizer = GemmaSentencePieceTokenizer(FLAGSHIP / "siglip2_tokenizer.model")
        self.sig_vis_inp = self.sig_vis.get_inputs()[0].name
        self.sig_txt_inp = self.sig_txt.get_inputs()[0].name
        self.gaze_inp = self.gaze_sess.get_inputs()[0].name

        # YOLO11m-seg with proto masks
        self.yolo = Interpreter(model_path=str(FLAGSHIP / "yolo11m-seg-int8.tflite"), num_threads=threads)
        self.yolo.allocate_tensors()
        self.y_in = self.yolo.get_input_details()[0]
        self.y_box = self.y_scr = self.y_coef = self.y_proto = None
        for od in self.yolo.get_output_details():
            sh = tuple(od["shape"])
            if len(sh) == 3 and sh[1] == 4:
                self.y_box = od
            elif len(sh) == 3 and sh[1] >= 80:
                self.y_scr = od
            elif len(sh) == 3 and sh[1] == 32:
                self.y_coef = od
            elif len(sh) == 4 and sh[3] == 32:
                self.y_proto = od

        # MoveNet Lightning INT8
        self.pose = Interpreter(model_path=str(ASSETS / "pose_movenet_lightning_int8.tflite"), num_threads=threads)
        self.pose.allocate_tensors()
        self.p_in = self.pose.get_input_details()[0]
        self.p_out = self.pose.get_output_details()[0]

        # Precompute SigLIP 2 text prototypes once
        def enc_bank(prompts):
            vecs = []
            for pr in prompts:
                ids = self.tokenizer.tokenize(pr)[None]
                outs = self.sig_txt.run(None, {self.sig_txt_inp: ids})
                v = outs[1][0] if len(outs) > 1 else outs[0][0]
                vecs.append(l2norm(v))
            return np.stack(vecs, axis=0)

        self.role_pos = enc_bank(GROUP_ROLE_POSITIVE_PROMPTS)
        self.role_neg = enc_bank(GROUP_ROLE_NEGATIVE_PROMPTS)
        self.scene_protos = np.stack([l2norm(enc_bank(SCENE_6WAY_PROMPTS[k]).mean(axis=0)) for k in SCENE_KEYS], axis=0)

    def _run_u2net(self, img: Image.Image) -> tuple[np.ndarray, float, bool]:
        rs = img.resize((320, 320), Image.Resampling.BILINEAR)
        arr = np.asarray(rs, dtype=np.float32) / 255.0
        mx = float(arr.max())
        if mx > 1e-4:
            arr /= mx
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
        out = self.u2_sess.run(None, {self.u2_sess.get_inputs()[0].name: inp})[0][0, 0]
        mn, mx = float(out.min()), float(out.max())
        span = mx - mn
        if span < 0.08 or mx < 0.30:
            return np.zeros((320, 320), dtype=np.float32), 0.0, True
        norm = np.clip((out - mn) / max(0.08, max(0.65, mx) - mn), 0.0, 1.0).astype(np.float32)
        cov = float((norm >= 0.40).mean())
        return norm, cov, bool(cov < 0.015)

    def _run_depth(self, img: Image.Image) -> np.ndarray:
        rs = img.resize((252, 252), Image.Resampling.BILINEAR)
        arr = np.asarray(rs, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
        out = self.depth_sess.run(None, {self.depth_sess.get_inputs()[0].name: inp})[0][0]
        p2, p98 = float(np.percentile(out, 2)), float(np.percentile(out, 98))
        if p98 - p2 < 1e-4:
            return np.zeros_like(out, dtype=np.float32)
        return np.clip((out - p2) / (p98 - p2), 0.0, 1.0).astype(np.float32)

    def _run_yolo_with_masks(self, img: Image.Image, depth_map: np.ndarray):
        W, H = img.size
        size = int(self.y_in["shape"][1])
        scale = size / max(W, H)
        dw, dh = max(1, round(W * scale)), max(1, round(H * scale))
        ox, oy = (size - dw) // 2, (size - dh) // 2
        frame = np.full((size, size, 3), 114, dtype=np.uint8)
        frame[oy : oy + dh, ox : ox + dw] = np.asarray(img.resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.uint8)
        self.yolo.set_tensor(self.y_in["index"], frame[None])
        self.yolo.invoke()

        def dq(det):
            q = self.yolo.get_tensor(det["index"])[0]
            s, z = det["quantization"]
            return (q.astype(np.float32) - z) * s if s > 0 else q.astype(np.float32)

        boxes_f = dq(self.y_box)
        scores_f = dq(self.y_scr)
        coefs_f = dq(self.y_coef)
        protos_f = dq(self.y_proto)  # [pH, pW, 32]
        if boxes_f.max() > 2.0:
            boxes_f /= float(size)
        ph, pw, pc = protos_f.shape

        def decode_mask(coef_vec, box, grid):
            l, t, r, b = box
            ys = t + (np.arange(grid, dtype=np.float32) + 0.5) / grid * max(1e-4, b - t)
            xs = l + (np.arange(grid, dtype=np.float32) + 0.5) / grid * max(1e-4, r - l)
            py = np.clip(((oy + ys * dh) / size * ph).astype(np.int32), 0, ph - 1)
            px = np.clip(((ox + xs * dw) / size * pw).astype(np.int32), 0, pw - 1)
            sub = protos_f[py[:, None], px[None, :], :]  # [grid, grid, 32]
            return sigmoid(np.tensordot(sub, coef_vec, axes=([2], [0]))).astype(np.float32)

        def nms_cls(cls_ids, min_s, min_area, max_keep, grid):
            cands = []
            for cid in cls_ids:
                for a in np.flatnonzero(scores_f[cid] >= min_s):
                    cx, cy, bw, bh = boxes_f[:, int(a)]
                    if bw < 0.02 or bh < 0.02:
                        continue
                    l = max(0.0, min(1.0, ((cx - bw * 0.5) * size - ox) / dw))
                    t = max(0.0, min(1.0, ((cy - bh * 0.5) * size - oy) / dh))
                    r = max(0.0, min(1.0, ((cx + bw * 0.5) * size - ox) / dw))
                    b = max(0.0, min(1.0, ((cy + bh * 0.5) * size - oy) / dh))
                    if (r - l) < 0.03 or (b - t) < 0.03 or (r - l) * (b - t) < min_area:
                        continue
                    cands.append((float(scores_f[cid, int(a)]), cid, [l, t, r, b], coefs_f[:, int(a)]))
            cands.sort(key=lambda x: -x[0])
            kept = []
            for sc, cid, bx, cf in cands:
                dup = False
                for _, _, kb, _ in kept:
                    ix = max(0.0, min(bx[2], kb[2]) - max(bx[0], kb[0]))
                    iy = max(0.0, min(bx[3], kb[3]) - max(bx[1], kb[1]))
                    inter = ix * iy
                    a1 = (bx[2] - bx[0]) * (bx[3] - bx[1])
                    a2 = (kb[2] - kb[0]) * (kb[3] - kb[1])
                    if inter / max(1e-6, a1 + a2 - inter) >= 0.50:
                        dup = True
                        break
                if not dup:
                    kept.append((sc, cid, bx, cf))
                    if len(kept) >= max_keep:
                        break
            out = []
            for sc, cid, bx, cf in kept:
                m = decode_mask(cf, bx, grid)
                out.append({"score": sc, "cls": cid, "box": bx, "mask": m})
            return out

        persons = nms_cls([0], 0.24, 0.001, 24, 24)
        fg_objs = nms_cls(sorted(FG_OBJECT_CLASSES), 0.35, 0.04, 6, 32)
        dh_m, dw_m = depth_map.shape
        dom_rank, dom_area, dom_depth = 0.0, 0.0, -1.0
        for obj in fg_objs:
            bx = obj["box"]
            m = obj["mask"]
            mg = m.shape[0]
            ys = bx[1] + (np.arange(mg, dtype=np.float32) + 0.5) / mg * max(1e-4, bx[3] - bx[1])
            xs = bx[0] + (np.arange(mg, dtype=np.float32) + 0.5) / mg * max(1e-4, bx[2] - bx[0])
            dy = np.clip((ys * dh_m).astype(np.int32), 0, dh_m - 1)
            dx = np.clip((xs * dw_m).astype(np.int32), 0, dw_m - 1)
            dvals = depth_map[dy[:, None], dx[None, :]][m >= 0.45]
            if dvals.size >= 8:
                od = float(np.percentile(dvals, 65))
            else:
                x0, x1 = int(bx[0] * dw_m), max(int(bx[0] * dw_m) + 1, int(bx[2] * dw_m))
                y0, y1 = int(bx[1] * dh_m), max(int(bx[1] * dh_m) + 1, int(bx[3] * dh_m))
                od = float(np.percentile(depth_map[y0:y1, x0:x1], 65)) if (x1 > x0 and y1 > y0) else -1.0
            obj["depth"] = od
            area = (bx[2] - bx[0]) * (bx[3] - bx[1])
            rank = area * ((0.5 + od) if od >= 0.0 else 1.0) * max(0.35, min(1.0, obj["score"]))
            if rank > dom_rank:
                dom_rank, dom_area, dom_depth = rank, float(area), float(od)
        return persons, fg_objs, dom_area, dom_depth

    def _run_siglip_patches_and_scene(self, img: Image.Image):
        rs = img.resize((256, 256), Image.Resampling.BILINEAR)
        arr = (np.asarray(rs, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        lhs, pooled = self.sig_vis.run(["last_hidden_state", "pooler_output"], {self.sig_vis_inp: arr})
        p_vec = l2norm(pooled[0])
        tokens = lhs[0].reshape(16, 16, -1).astype(np.float32)
        logits = (self.scene_protos @ p_vec) * 100.0
        logits -= logits.max()
        ex = np.exp(logits)
        probs = ex / np.maximum(1e-12, ex.sum())
        scene_6way = {k: float(probs[i]) for i, k in enumerate(SCENE_KEYS)}
        return p_vec, tokens, scene_6way

    def _score_patch_roi(self, p_vec: np.ndarray, tokens: np.ndarray, nb) -> tuple[float, float]:
        l, t, r, b = nb
        bw, bh = r - l, b - t
        bx0 = max(0.0, min(1.0, l - bw * 0.15)) * 16.0
        by0 = max(0.0, min(1.0, t - bh * 0.10)) * 16.0
        bx1 = max(0.0, min(1.0, r + bw * 0.15)) * 16.0
        by1 = max(0.0, min(1.0, b + bh * 0.35)) * 16.0
        ix0, iy0 = max(0, min(15, int(bx0))), max(0, min(15, int(by0)))
        ix1, iy1 = min(16, max(ix0 + 1, math.ceil(bx1))), min(16, max(iy0 + 1, math.ceil(by1)))
        acc = np.zeros(tokens.shape[2], dtype=np.float32)
        w_sum = 0.0
        for py in range(iy0, iy1):
            oy = max(0.01, min(by1, py + 1.0) - max(by0, float(py)))
            for px in range(ix0, ix1):
                ox = max(0.01, min(bx1, px + 1.0) - max(bx0, float(px)))
                wt = ox * oy
                acc += tokens[py, px] * wt
                w_sum += wt
        if w_sum <= 0.0:
            return 0.0, 0.5
        roi = l2norm(acc / w_sum)
        margin = float((self.role_pos @ roi).mean() - (self.role_neg @ roi).mean())
        contrast = float(np.clip(1.0 - float(np.dot(roi, p_vec)), 0.0, 2.0))
        return margin, contrast

    def _score_saliency_detailed(self, sal_mask, depth_map, nb, person_obj, fg_objs):
        mh, mw = sal_mask.shape
        dh, dw = depth_map.shape
        l, t, r, b = nb
        bw, bh = r - l, b - t
        cx0, cx1 = max(0, min(dw - 1, int((l + bw * 0.2) * dw))), max(1, min(dw, int((r - bw * 0.2) * dw)))
        cy0, cy1 = max(0, min(dh - 1, int((t + bh * 0.2) * dh))), max(1, min(dh, int((b - bh * 0.2) * dh)))
        f_dep_patch = depth_map[cy0 : max(cy0 + 1, cy1), cx0 : max(cx0 + 1, cx1)]
        face_depth = float(np.percentile(f_dep_patch, 45)) if f_dep_patch.size else 0.5

        blockers = [o for o in fg_objs if o.get("depth", -1.0) >= face_depth + 0.08]

        def blocked_mask(ny_arr, nx_arr):
            if not blockers:
                return None
            bm = np.zeros((len(ny_arr), len(nx_arr)), dtype=bool)
            for ob in blockers:
                bl, bt, br, bb = ob["box"]
                m = ob["mask"]
                mg = m.shape[0]
                in_y = (ny_arr >= bt) & (ny_arr <= bb)
                in_x = (nx_arr >= bl) & (nx_arr <= br)
                if not (in_y.any() and in_x.any()):
                    continue
                yi = np.flatnonzero(in_y)
                xi = np.flatnonzero(in_x)
                my = np.clip(((ny_arr[yi] - bt) / max(1e-4, bb - bt) * mg).astype(np.int32), 0, mg - 1)
                mx = np.clip(((nx_arr[xi] - bl) / max(1e-4, br - bl) * mg).astype(np.int32), 0, mg - 1)
                bm[np.ix_(yi, xi)] |= m[np.ix_(my, mx)] >= 0.45
            return bm

        def sample_rect(rl, rt, rr, rb):
            sx0, sx1 = max(0, min(mw - 1, int(rl * mw))), min(mw, max(int(rl * mw) + 1, int(rr * mw)))
            sy0, sy1 = max(0, min(mh - 1, int(rt * mh))), min(mh, max(int(rt * mh) + 1, int(rb * mh)))
            ny = (np.arange(sy0, sy1, dtype=np.float32) + 0.5) / mh
            nx = (np.arange(sx0, sx1, dtype=np.float32) + 0.5) / mw
            dy = np.clip((ny * dh).astype(np.int32), 0, dh - 1)
            dx = np.clip((nx * dw).astype(np.int32), 0, dw - 1)
            d_sub = depth_map[np.ix_(dy, dx)]
            compat = 1.0 - np.clip((d_sub - (face_depth + 0.08)) / 0.10, 0.0, 1.0)
            bm = blocked_mask(ny, nx)
            if bm is not None:
                compat[bm] = 0.0
            return float((sal_mask[sy0:sy1, sx0:sx1] * compat).mean())

        face_only = sample_rect(max(0.0, l - bw * 0.025), max(0.0, t - bh * 0.025), min(1.0, r + bw * 0.025), min(1.0, b + bh * 0.025))
        outer = sample_rect(max(0.0, l - bw * 0.9), max(0.0, t - bh * 0.9), min(1.0, r + bw * 0.9), min(1.0, b + bh * 0.9))
        local_contrast = float(np.clip(face_only - outer, -1.0, 1.0))

        if person_obj is not None:
            pb = person_obj["box"]
            pm = person_obj["mask"]
            mg = pm.shape[0]
            ny = pb[1] + (np.arange(mg, dtype=np.float32) + 0.5) / mg * max(1e-4, pb[3] - pb[1])
            nx = pb[0] + (np.arange(mg, dtype=np.float32) + 0.5) / mg * max(1e-4, pb[2] - pb[0])
            keep_y = (ny >= b) & (ny <= min(1.0, b + bh * 2.6))
            if keep_y.any():
                sy = np.clip((ny[keep_y] * mh).astype(np.int32), 0, mh - 1)
                sx = np.clip((nx * mw).astype(np.int32), 0, mw - 1)
                dy = np.clip((ny[keep_y] * dh).astype(np.int32), 0, dh - 1)
                dx = np.clip((nx * dw).astype(np.int32), 0, dw - 1)
                probs = pm[keep_y]
                compat = 1.0 - np.clip((depth_map[np.ix_(dy, dx)] - (face_depth + 0.08)) / 0.10, 0.0, 1.0)
                bm = blocked_mask(ny[keep_y], nx)
                if bm is not None:
                    compat[bm] = 0.0
                wt = np.where(probs >= 0.45, probs, 0.0)
                ws = float(wt.sum())
                torso = float((sal_mask[np.ix_(sy, sx)] * wt * compat).sum() / ws) if ws >= 3.0 else face_only
            else:
                torso = face_only
        else:
            tt, tb = b, min(1.0, b + bh * 2.2)
            torso = sample_rect(max(0.0, l - bw * 0.4), tt, min(1.0, r + bw * 0.4), tb) if (tb - tt >= 0.02) else face_only
        tc = torso * 0.92 if face_only >= 0.22 else min(torso * 0.45, face_only * 2.0 + 0.08)
        combined = float(np.clip(max(face_only, tc), 0.0, 1.0))
        return combined, face_only, local_contrast, face_depth

    def _run_gaze(self, img: Image.Image, nb, abs_yaw: float):
        W, H = img.size
        cx, cy = 0.5 * (nb[0] + nb[2]) * W, 0.5 * (nb[1] + nb[3]) * H
        half = max((nb[2] - nb[0]) * W, (nb[3] - nb[1]) * H) * 0.60
        x0, y0 = max(0, min(W - 2, int(cx - half))), max(0, min(H - 2, int(cy - half)))
        x1, y1 = min(W, max(x0 + 2, int(cx + half))), min(H, max(y0 + 2, int(cy + half)))
        crop = img.crop((x0, y0, x1, y1)).resize((448, 448), Image.Resampling.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
        yaw_l, pitch_l = self.gaze_sess.run(["yaw", "pitch"], {self.gaze_inp: inp})
        yaw_d, y_conf = decode_gaze_angle_and_conf(yaw_l[0])
        pitch_d, p_conf = decode_gaze_angle_and_conf(pitch_l[0])
        ec = score_camera_eye_contact(yaw_d, pitch_d, 0.5 * (nb[0] + nb[2]), 0.5 * (nb[1] + nb[3]), abs_yaw)
        return ec, yaw_d, 0.5 * (y_conf + p_conf)

    def _run_raw_norm(self, img: Image.Image, nb) -> float:
        if self.glint_sess is None or self.glint_inp is None:
            return 20.0
        W, H = img.size
        l, t, r, b = nb
        cx, cy = 0.5 * (l + r) * W, 0.5 * (t + b) * H
        half = max((r - l) * W, (b - t) * H) * 0.62
        x0, y0 = max(0, min(W - 4, int(cx - half))), max(0, min(H - 4, int(cy - half)))
        x1, y1 = min(W, max(x0 + 4, int(cx + half))), min(H, max(y0 + 4, int(cy + half)))
        crop = img.crop((x0, y0, x1, y1)).resize((112, 112), Image.Resampling.BILINEAR)
        arr = ((np.asarray(crop, dtype=np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        vec = self.glint_sess.run(None, {self.glint_inp: arr})[0][0]
        return float(np.linalg.norm(vec))

    def _run_movenet(self, img: Image.Image, nb, p_box):
        W, H = img.size
        fw, fh = max(1e-4, nb[2] - nb[0]), max(1e-4, nb[3] - nb[1])
        fcx = 0.5 * (nb[0] + nb[2])
        if p_box is not None:
            pw, ph = max(1e-4, p_box[2] - p_box[0]), max(1e-4, p_box[3] - p_box[1])
            cl, cr = min(nb[0] - fw * 0.8, p_box[0] - pw * 0.12), max(nb[2] + fw * 0.8, p_box[2] + pw * 0.12)
            ct, cb = min(nb[1] - fh * 0.45, p_box[1] - ph * 0.05), min(p_box[3] + ph * 0.08, nb[3] + fh * 4.2)
        else:
            cl, cr, ct, cb = fcx - fw * 2.2, fcx + fw * 2.2, nb[1] - fh * 0.55, nb[3] + fh * 3.8
        x0, y0 = max(0, min(W - 4, int(cl * W))), max(0, min(H - 4, int(ct * H)))
        x1, y1 = min(W, max(x0 + 4, int(cr * W))), min(H, max(y0 + 4, int(cb * H)))
        cw, ch = max(4, x1 - x0), max(4, y1 - y0)
        side = max(cw, ch)
        pad_l, pad_t = (side - cw) // 2, (side - ch) // 2
        can = Image.new("RGB", (side, side), (0, 0, 0))
        can.paste(img.crop((x0, y0, x1, y1)), (pad_l, pad_t))
        inp = np.asarray(can.resize((192, 192), Image.Resampling.BILINEAR), dtype=np.uint8)[None]
        self.pose.set_tensor(self.p_in["index"], inp)
        self.pose.invoke()
        raw = self.pose.get_tensor(self.p_out["index"])[0, 0]  # [17, 3] (y, x, conf)
        kp_img = np.empty((17, 3), dtype=np.float32)
        kp_img[:, 0] = (x0 + raw[:, 1] * side - pad_l) / float(W)
        kp_img[:, 1] = (y0 + raw[:, 0] * side - pad_t) / float(H)
        kp_img[:, 2] = raw[:, 2]
        return score_movenet_full(kp_img, nb)

    def extract_photo(self, img: Image.Image, faces: list[dict], run_gaze_limit: int = 12, run_pose_limit: int = 10) -> dict:
        sal_mask, mask_fg_cov, has_no_fg = self._run_u2net(img)
        depth_map = self._run_depth(img)
        z_focus, focus_conf = estimate_optical_focus_plane(depth_map, img)
        persons, fg_objs, dom_area, dom_depth = self._run_yolo_with_masks(img, depth_map)
        p_vec, tokens, scene_6way = self._run_siglip_patches_and_scene(img)
        yolo_boxes_simple = [(p["score"], p["box"]) for p in persons]
        obj_boxes = [o["box"] for o in fg_objs]
        max_scene_ph = max((p["box"][3] - p["box"][1] for p in persons if p["score"] >= 0.45), default=0.0)

        out_faces = []
        raw_boxes = [f["norm_box"] for f in faces]
        gaze_yaws = [float("nan")] * len(faces)
        gaze_confs = [-1.0] * len(faces)
        depths = []
        # Rank largest faces first for gaze/pose budget parity with Kotlin
        order_desc = sorted(range(len(faces)), key=lambda i: -(raw_boxes[i][2] - raw_boxes[i][0]))
        gaze_set = set(order_desc[:run_gaze_limit])
        pose_set = set(order_desc[:run_pose_limit])

        for i, f in enumerate(faces):
            nb = f["norm_box"]
            y_sc, m_ph, m_area, m_pb = match_face_to_yolo(nb, yolo_boxes_simple)
            matched_p = None
            mask_cov = -1.0
            if m_pb is not None:
                for p in persons:
                    if p["box"] == m_pb:
                        matched_p = p
                        # Person mask coverage inside face box
                        pm = p["mask"]
                        mg = pm.shape[0]
                        u0 = max(0, min(mg - 1, int((nb[0] - m_pb[0]) / max(1e-4, m_pb[2] - m_pb[0]) * mg)))
                        u1 = min(mg, max(u0 + 1, math.ceil((nb[2] - m_pb[0]) / max(1e-4, m_pb[2] - m_pb[0]) * mg)))
                        v0 = max(0, min(mg - 1, int((nb[1] - m_pb[1]) / max(1e-4, m_pb[3] - m_pb[1]) * mg)))
                        v1 = min(mg, max(v0 + 1, math.ceil((nb[3] - m_pb[1]) / max(1e-4, m_pb[3] - m_pb[1]) * mg)))
                        mask_cov = float(pm[v0:v1, u0:u1].mean())
                        break
            if has_no_fg:
                ai_sal, face_sal, sal_lc = 0.0, 0.0, 0.0
                _, _, _, face_dep = self._score_saliency_detailed(sal_mask, depth_map, nb, matched_p, fg_objs)
            else:
                ai_sal, face_sal, sal_lc, face_dep = self._score_saliency_detailed(sal_mask, depth_map, nb, matched_p, fg_objs)
            depths.append(face_dep)
            patch_rm, patch_sc = self._score_patch_roi(p_vec, tokens, nb)
            sharp = float(f.get("sharpness", -1.0))
            edge = float(f.get("edge_acuity", -1.0))
            if sharp < 0.0 or edge < 0.0:
                sharp, edge = compute_face_sharpness_and_edge(img, nb)
            abs_yaw = float(f.get("abs_euler_y", abs(float(f.get("euler_y", 0.0)))))
            if i in gaze_set:
                ec, gy, gc = self._run_gaze(img, nb, abs_yaw)
            else:
                ec, gy, gc = -1.0, float("nan"), -1.0
            gaze_yaws[i] = gy
            gaze_confs[i] = gc
            if i in pose_set:
                torso_eng, arms_eng = self._run_movenet(img, nb, m_pb)
            else:
                torso_eng, arms_eng = -1.0, -1.0

            rec = dict(f)
            rec.update(
                ai_saliency=ai_sal,
                face_only_saliency=face_sal,
                saliency_local_contrast=sal_lc,
                ai_depth=face_dep,
                depth_offset_from_focus=(face_dep - z_focus) if z_focus >= 0.0 else 0.0,
                focus_plane_confidence=focus_conf,
                matched_person_height=float(m_ph),
                yolo_person_score=float(y_sc),
                person_mask_coverage=float(mask_cov),
                sharpness=sharp,
                edge_acuity=edge,
                patch_role_margin=patch_rm,
                patch_scene_contrast=patch_sc,
                gaze_eye_contact=float(ec),
                gaze_confidence=float(gc),
                torso_engagement=float(torso_eng),
                arms_engaged=float(arms_eng),
                dominant_fg_obj_area=float(dom_area),
                dominant_fg_obj_depth=float(dom_depth),
                raw_feature_norm=float(f["raw_feature_norm"]) if "raw_feature_norm" in f else self._run_raw_norm(img, nb),
            )
            out_faces.append(rec)

        # Compute person-relative depth plane + mutual/focal gaze across all faces
        d_arr = np.asarray(depths, dtype=np.float32)
        d_min, d_max = float(d_arr.min()) if len(d_arr) else 0.0, float(d_arr.max()) if len(d_arr) else 1.0
        eff_span = max(0.24, d_max - d_min)
        in_fg_flags = [True if (d_max - d_min < 0.08 or len(d_arr) < 2) else (d >= 0.5 * (d_min + d_max) - 0.05) for d in depths]
        for i, rec in enumerate(out_faces):
            rec["rel_depth"] = float(np.clip(1.0 - (d_max - depths[i]) / eff_span, 0.0, 1.0)) if len(d_arr) else 0.5
            rec["mutual_or_focal_gaze"] = compute_mutual_or_focal_gaze(
                i, raw_boxes[i], gaze_yaws[i], gaze_confs[i], raw_boxes, in_fg_flags, obj_boxes
            )

        has_larger_nf = any(
            p["score"] >= 0.50 and (p["box"][3] - p["box"][1]) >= 0.32 and
            all(not (p["box"][0] - 0.02 <= 0.5 * (nb[0] + nb[2]) <= p["box"][2] + 0.02 and
                     p["box"][1] - 0.03 <= 0.5 * (nb[1] + nb[3]) <= p["box"][1] + (p["box"][3] - p["box"][1]) * 0.48)
                for nb in raw_boxes)
            for p in persons
        )
        return {
            "mask_fg_coverage": mask_fg_cov,
            "has_no_fg": has_no_fg,
            "scene_person_count": len(persons),
            "max_scene_person_height": float(max_scene_ph),
            "has_larger_non_face_fg_person": bool(has_larger_nf),
            "dominant_fg_obj_area": float(dom_area),
            "dominant_fg_obj_depth": float(dom_depth),
            "z_focus": float(z_focus),
            "focus_plane_confidence": float(focus_conf),
            "scene_6way": scene_6way,
            "faces": out_faces,
        }


def enrich_file(extractor: RichFeatureExtractor, in_path: Path, out_path: Path):
    data = json.loads(in_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        out_photos = []
        for idx, p in enumerate(data["photos"]):
            ds = p.get("source_dataset", "")
            sp = p.get("source_path", "")
            if ds == "WIDER_val":
                raw = wz.read("WIDER_val/images/" + sp)
            elif ds == "coco_val2017":
                raw = cz.read("val2017/" + sp)
            elif os.path.isfile(sp):
                raw = Path(sp).read_bytes()
            else:
                out_photos.append(p)
                continue
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            rich = extractor.extract_photo(img, p["faces"])
            np_rec = dict(p)
            np_rec.update(rich)
            out_photos.append(np_rec)
            if (idx + 1) % 20 == 0 or idx + 1 == len(data["photos"]):
                print(f"  {out_path.name}: {idx + 1}/{len(data['photos'])} ({time.perf_counter() - t0:.1f}s)", flush=True)
    data["photos"] = out_photos
    out_path.write_text(json.dumps(data), encoding="utf-8")
    print(f"Wrote {out_path} ({len(out_photos)} photos)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["enrich"], default="enrich")
    ap.add_argument("--which", choices=["dev", "v2", "both"], default="both")
    args = ap.parse_args()
    ext = RichFeatureExtractor(threads=min(8, os.cpu_count() or 4))
    if args.which in ("dev", "both"):
        enrich_file(ext, BUILD / "eval" / "role_bench_features.json", BUILD / "eval" / "role_bench_features_v2rich.json")
    if args.which in ("v2", "both"):
        enrich_file(ext, BUILD / "eval" / "role_v2_features.json", BUILD / "eval" / "role_v2_features_v2rich.json")


if __name__ == "__main__":
    main()
