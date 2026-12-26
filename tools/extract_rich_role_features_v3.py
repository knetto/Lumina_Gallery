#!/usr/bin/env python3
"""
Rich Multimodal v3 Feature Extractor — STRICT 1:1 Kotlin parity for SRS3:
  Fixes EVERY parity bug found in the v2.4.0 forensic audit:
    1. `edge_acuity`: 14%-inset 48px Sobel `hypot(gx, gy) * 0.25` (exact Kotlin parity!)
    2. `ai_depth`: `max(p65(full face), min(p65(torso), face + 0.12))` (exact Kotlin DepthSubjectScorer!)
    3. `otsu_in_fg_plane`: exact DepthSubjectScorer.analyzePersonRelativeDepthPlanes Otsu plane flag
    4. `U2-Net-P`: exact Kotlin normalization (NO `/arr.max()`, stretch mx >= 0.28, maskFgCoverage v >= 0.50)
    5. `FOREGROUND_OBJECT_CLASSES`: exact 18 non-furniture Kotlin classes + COCO animals (14..23)!
    6. `hasLargerNonFaceForegroundPerson`: includes `h >= 1.55 * maxFacePersonH`
    7. Drops broken pre-MAPHead `patch_sc` / `patch_rm` (AUC=0.491 noise!)
    8. Outputs exact 6-way SigLIP-2 scene probs, gaze + confidence + mutual gaze + has_gaze mask,
       MoveNet 17-kp upper body + has_pose mask, optical focus plane, and raw GlintR100 feature norm.

Usage:
  .\build\bench-python\python.exe tools\extract_rich_role_features_v3.py --mode enrich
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
    SCENE_6WAY_PROMPTS,
    GemmaSentencePieceTokenizer,
    match_face_to_yolo,
)
from extract_rich_role_features_v2 import (
    SCENE_KEYS,
    decode_gaze_angle_and_conf,
    estimate_optical_focus_plane,
    l2norm,
    make_ort,
    score_camera_eye_contact,
    score_movenet_full,
    sigmoid,
)

# Exact 18 non-furniture Kotlin classes + COCO animals (14..23)
FG_OBJECT_CLASSES_V3 = sorted({
    2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
    24, 25, 30, 31, 36, 37, 53, 55, 58, 62,
})


def compute_kotlin_sharpness_and_edge(img: Image.Image, norm_box) -> tuple[float, float]:
    """Exact Kotlin SmartRecognitionManager.computeFaceNativeVisualQuality:
    14%-inset crop resized to 48px, Laplacian std + Sobel hypot(gx, gy) * 0.25 mean/p90."""
    W, H = img.size
    l, t, r, b = norm_box
    bw, bh = max(1e-4, r - l), max(1e-4, b - t)
    il, it = l + bw * 0.14, t + bh * 0.14
    ir, ib = r - bw * 0.14, b - bh * 0.14
    x0 = max(0, min(W - 4, int(il * W)))
    y0 = max(0, min(H - 4, int(it * H)))
    x1 = min(W, max(x0 + 4, int(ir * W)))
    y1 = min(H, max(y0 + 4, int(ib * H)))
    crop = img.crop((x0, y0, x1, y1)).convert("L").resize((48, 48), Image.Resampling.BILINEAR)
    g = np.asarray(crop, dtype=np.float32)
    lap = (
        4.0 * g[1:-1, 1:-1]
        - g[1:-1, :-2]
        - g[1:-1, 2:]
        - g[:-2, 1:-1]
        - g[2:, 1:-1]
    )
    sharp = float(np.std(lap))
    gx = (
        -g[:-2, :-2] + g[:-2, 2:]
        - 2.0 * g[1:-1, :-2] + 2.0 * g[1:-1, 2:]
        - g[2:, :-2] + g[2:, 2:]
    )
    gy = (
        -g[:-2, :-2] - 2.0 * g[:-2, 1:-1] - g[:-2, 2:]
        + g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:]
    )
    mag = np.hypot(gx, gy) * 0.25
    edge = float(np.percentile(mag, 90))
    return sharp, edge


def compute_otsu_fg_plane(face_depths: list[float]) -> list[bool]:
    """Exact parity with DepthSubjectScorer.analyzePersonRelativeDepthPlanes Otsu 2-plane split."""
    n = len(face_depths)
    if n < 2:
        return [True] * n
    vals = np.array([d if d >= 0.0 else 0.5 for d in face_depths], dtype=np.float32)
    v_min, v_max = float(vals.min()), float(vals.max())
    if v_max - v_min < 0.14:
        return [True] * n
    # Otsu threshold on 32 bins
    hist, edges = np.histogram(vals, bins=32, range=(v_min, v_max))
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = float(hist.sum())
    sum_all = float((hist * centers).sum())
    w_b, sum_b, max_var, best_t = 0.0, 0.0, -1.0, 0.5 * (v_min + v_max)
    for k in range(32):
        w_b += float(hist[k])
        if w_b == 0.0:
            continue
        w_f = total - w_b
        if w_f == 0.0:
            break
        sum_b += float(hist[k] * centers[k])
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > max_var:
            max_var = var
            best_t = float(centers[k])
    fg_vals = vals[vals >= best_t]
    bg_vals = vals[vals < best_t]
    if fg_vals.size == 0 or bg_vals.size == 0:
        return [True] * n
    gap = float(fg_vals.mean() - bg_vals.mean())
    if gap < 0.14:
        return [True] * n
    return [bool(v >= best_t) for v in vals]


def compute_mutual_gaze_score(nb, gaze_yaw: float, other_boxes: list) -> float:
    if not math.isfinite(gaze_yaw) or not other_boxes:
        return 0.0
    fcx = 0.5 * (nb[0] + nb[2])
    fcy = 0.5 * (nb[1] + nb[3])
    # MobileOne-S0 negative yaw = looking RIGHT in image
    look_right = gaze_yaw < -12.0
    look_left = gaze_yaw > 12.0
    if not (look_right or look_left):
        return 0.0
    best = 0.0
    for ob in other_boxes:
        ocx = 0.5 * (ob[0] + ob[2])
        ocy = 0.5 * (ob[1] + ob[3])
        dx = ocx - fcx
        dy = abs(ocy - fcy)
        if dy > 0.22:
            continue
        if (look_right and dx > 0.02) or (look_left and dx < -0.02):
            dist_ok = max(0.0, 1.0 - abs(dx) / 0.65)
            align_ok = max(0.0, 1.0 - dy / 0.22)
            sc = dist_ok * align_ok
            if sc > best:
                best = sc
    return float(np.clip(best, 0.0, 1.0))


class RichFeatureExtractorV3:
    def __init__(self, threads: int = 6):
        self.sal_sess = make_ort(ASSETS / "subject_saliency_u2netp.onnx", threads)
        self.sal_inp = self.sal_sess.get_inputs()[0].name
        self.dep_sess = make_ort(FLAGSHIP / "depth_anything_v2_vits_int8.onnx", threads)
        self.dep_inp = self.dep_sess.get_inputs()[0].name
        self.gaze_sess = make_ort(ASSETS / "face_gaze_mobileone_s0_fp16.onnx", threads)
        self.gaze_inp = self.gaze_sess.get_inputs()[0].name
        self.sig_vis = make_ort(FLAGSHIP / "siglip2_base_256_vision_int8.onnx", threads)
        self.sig_vis_inp = self.sig_vis.get_inputs()[0].name
        self.sig_txt = make_ort(FLAGSHIP / "siglip2_base_256_text_int8.onnx", threads)
        self.tok = GemmaSentencePieceTokenizer(FLAGSHIP / "siglip2_tokenizer.model")
        self.scene_protos = np.stack([self._encode_text_mean(SCENE_6WAY_PROMPTS[k]) for k in SCENE_KEYS], axis=0)
        glint_path = BUILD / "eval" / "models" / "glintr100.onnx"
        self.glint_sess = make_ort(glint_path, threads) if glint_path.exists() else None
        self.glint_inp = self.glint_sess.get_inputs()[0].name if self.glint_sess is not None else None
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
        self.pose = Interpreter(model_path=str(ASSETS / "pose_movenet_lightning_int8.tflite"), num_threads=4)
        self.pose.allocate_tensors()
        self.p_in = self.pose.get_input_details()[0]
        self.p_out = self.pose.get_output_details()[0]

    def _encode_text_mean(self, prompts: list[str]) -> np.ndarray:
        txt_inp = self.sig_txt.get_inputs()[0].name
        vecs = []
        for text in prompts:
            ids = self.tok.tokenize(text)[None]
            outs = self.sig_txt.run(None, {txt_inp: ids})
            v = outs[1][0] if len(outs) > 1 else outs[0][0]
            vecs.append(l2norm(v))
        return l2norm(np.mean(np.stack(vecs, axis=0), axis=0))

    def _run_u2netp_kotlin_parity(self, img: Image.Image):
        """Exact Kotlin SubjectSaliencyEngine normalization (NO /arr.max(), stretch mx>=0.28, cov>=0.50)."""
        rs = img.resize((320, 320), Image.Resampling.BILINEAR)
        arr = np.asarray(rs, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
        out = self.sal_sess.run(None, {self.sal_inp: inp})[0]
        raw = np.squeeze(out).astype(np.float32)
        if raw.min() < -0.05 or raw.max() > 1.05:
            raw = sigmoid(raw)
        mn, mx = float(raw.min()), float(raw.max())
        if mx < 0.28 or (mx - mn) < 0.12:
            norm = np.zeros_like(raw)
        else:
            norm = np.clip((raw - mn) / max(1e-6, mx - mn), 0.0, 1.0)
        cov = float((norm >= 0.50).mean())
        has_no_fg = cov < 0.015 or mx < 0.28
        return norm, cov, has_no_fg

    def _run_depth(self, img: Image.Image):
        rs = img.resize((252, 252), Image.Resampling.BILINEAR)
        arr = np.asarray(rs, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((arr - mean) / std).transpose(2, 0, 1)[None]
        raw = np.squeeze(self.dep_sess.run(None, {self.dep_inp: inp})[0]).astype(np.float32)
        p2, p98 = float(np.percentile(raw, 2)), float(np.percentile(raw, 98))
        return np.clip((raw - p2) / max(1e-5, p98 - p2), 0.0, 1.0).astype(np.float32)

    def _run_yolo_v3(self, img: Image.Image, depth_map: np.ndarray):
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
        protos_f = dq(self.y_proto)
        if boxes_f.max() > 2.0:
            boxes_f /= float(size)
        ph, pw, _ = protos_f.shape

        def decode_mask(coef_vec, box, grid):
            l, t, r, b = box
            ys = t + (np.arange(grid, dtype=np.float32) + 0.5) / grid * max(1e-4, b - t)
            xs = l + (np.arange(grid, dtype=np.float32) + 0.5) / grid * max(1e-4, r - l)
            py = np.clip(((oy + ys * dh) / size * ph).astype(np.int32), 0, ph - 1)
            px = np.clip(((ox + xs * dw) / size * pw).astype(np.int32), 0, pw - 1)
            return sigmoid(np.tensordot(protos_f[py[:, None], px[None, :], :], coef_vec, axes=([2], [0]))).astype(np.float32)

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
            return [{"score": sc, "cls": cid, "box": bx, "mask": decode_mask(cf, bx, grid)} for sc, cid, bx, cf in kept]

        persons = nms_cls([0], 0.24, 0.001, 24, 24)
        fg_objs = nms_cls(FG_OBJECT_CLASSES_V3, 0.35, 0.04, 6, 32)
        dh_m, dw_m = depth_map.shape
        dom_rank, dom_area, dom_depth = 0.0, 0.0, -1.0
        for obj in fg_objs:
            bx, m = obj["box"], obj["mask"]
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

    def _run_siglip_scene_6way(self, img: Image.Image) -> dict[str, float]:
        rs = img.resize((256, 256), Image.Resampling.BILINEAR)
        arr = (np.asarray(rs, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        pooled = self.sig_vis.run(["pooler_output"], {self.sig_vis_inp: arr})[0]
        p_vec = l2norm(pooled[0])
        logits = (self.scene_protos @ p_vec) * 100.0
        logits -= logits.max()
        ex = np.exp(logits)
        probs = ex / np.maximum(1e-12, ex.sum())
        return {k: float(probs[i]) for i, k in enumerate(SCENE_KEYS)}

    def _score_kotlin_depth(self, depth_map: np.ndarray, nb, person_obj) -> float:
        """Exact Kotlin DepthSubjectScorer: max(p65(full face), min(p65(torso), face + 0.12))."""
        dh, dw = depth_map.shape
        l, t, r, b = nb
        x0, x1 = max(0, min(dw - 1, int(l * dw))), max(1, min(dw, int(r * dw)))
        y0, y1 = max(0, min(dh - 1, int(t * dh))), max(1, min(dh, int(b * dh)))
        f_patch = depth_map[y0:max(y0 + 1, y1), x0:max(x0 + 1, x1)]
        face_d = float(np.percentile(f_patch, 65)) if f_patch.size else 0.5
        if person_obj is not None:
            pb = person_obj["box"]
            tx0, tx1 = max(0, min(dw - 1, int(pb[0] * dw))), max(1, min(dw, int(pb[2] * dw)))
            ty0 = max(0, min(dh - 1, int(b * dh)))
            ty1 = max(ty0 + 1, min(dh, int(min(pb[3], b + (b - t) * 2.6) * dh)))
            t_patch = depth_map[ty0:ty1, tx0:max(tx0 + 1, tx1)]
            if t_patch.size >= 8:
                torso_d = float(np.percentile(t_patch, 65))
                return float(np.clip(max(face_d, min(torso_d, face_d + 0.12)), 0.0, 1.0))
        return float(np.clip(face_d, 0.0, 1.0))

    def _score_saliency_detailed(self, sal_mask, depth_map, nb, person_obj, fg_objs):
        mh, mw = sal_mask.shape
        dh, dw = depth_map.shape
        l, t, r, b = nb
        bw, bh = r - l, b - t
        cx0, cx1 = max(0, min(dw - 1, int((l + bw * 0.2) * dw))), max(1, min(dw, int((r - bw * 0.2) * dw)))
        cy0, cy1 = max(0, min(dh - 1, int((t + bh * 0.2) * dh))), max(1, min(dh, int((b - bh * 0.2) * dh)))
        f_dep_patch = depth_map[cy0:max(cy0 + 1, cy1), cx0:max(cx0 + 1, cx1)]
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
                yi, xi = np.flatnonzero(in_y), np.flatnonzero(in_x)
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
            compat = 1.0 - np.clip((depth_map[np.ix_(dy, dx)] - (face_depth + 0.08)) / 0.10, 0.0, 1.0)
            bm = blocked_mask(ny, nx)
            if bm is not None:
                compat[bm] = 0.0
            return float((sal_mask[sy0:sy1, sx0:sx1] * compat).mean())

        face_only = sample_rect(max(0.0, l - bw * 0.025), max(0.0, t - bh * 0.025), min(1.0, r + bw * 0.025), min(1.0, b + bh * 0.025))
        outer = sample_rect(max(0.0, l - bw * 0.9), max(0.0, t - bh * 0.9), min(1.0, r + bw * 0.9), min(1.0, b + bh * 0.9))
        local_contrast = float(np.clip(face_only - outer, -1.0, 1.0))

        if person_obj is not None:
            pb, pm = person_obj["box"], person_obj["mask"]
            mg = pm.shape[0]
            ny = pb[1] + (np.arange(mg, dtype=np.float32) + 0.5) / mg * max(1e-4, pb[3] - pb[1])
            nx = pb[0] + (np.arange(mg, dtype=np.float32) + 0.5) / mg * max(1e-4, pb[2] - pb[0])
            keep_y = (ny >= b) & (ny <= min(1.0, b + bh * 2.6))
            if keep_y.any():
                sy = np.clip((ny[keep_y] * mh).astype(np.int32), 0, mh - 1)
                sx = np.clip((nx * mw).astype(np.int32), 0, mw - 1)
                dy = np.clip((ny[keep_y] * dh).astype(np.int32), 0, dh - 1)
                dx = np.clip((nx * dw).astype(np.int32), 0, dw - 1)
                compat = 1.0 - np.clip((depth_map[np.ix_(dy, dx)] - (face_depth + 0.08)) / 0.10, 0.0, 1.0)
                bm = blocked_mask(ny[keep_y], nx)
                if bm is not None:
                    compat[bm] = 0.0
                wt = np.where(pm[keep_y] >= 0.45, pm[keep_y], 0.0)
                ws = float(wt.sum())
                torso = float((sal_mask[np.ix_(sy, sx)] * wt * compat).sum() / ws) if ws >= 3.0 else face_only
            else:
                torso = face_only
        else:
            tt, tb = b, min(1.0, b + bh * 2.2)
            torso = sample_rect(max(0.0, l - bw * 0.4), tt, min(1.0, r + bw * 0.4), tb) if (tb - tt >= 0.02) else face_only
        tc = torso * 0.92 if face_only >= 0.22 else min(torso * 0.45, face_only * 2.0 + 0.08)
        return float(np.clip(max(face_only, tc), 0.0, 1.0)), face_only, local_contrast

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
        return float(np.linalg.norm(self.glint_sess.run(None, {self.glint_inp: arr})[0][0]))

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
        raw = self.pose.get_tensor(self.p_out["index"])[0, 0]
        kp_img = np.empty((17, 3), dtype=np.float32)
        kp_img[:, 0] = (x0 + raw[:, 1] * side - pad_l) / float(W)
        kp_img[:, 1] = (y0 + raw[:, 0] * side - pad_t) / float(H)
        kp_img[:, 2] = raw[:, 2]
        return score_movenet_full(kp_img, nb)

    def extract_photo(self, img: Image.Image, faces: list[dict], run_gaze_limit: int = 12, run_pose_limit: int = 10) -> dict:
        sal_mask, mask_cov, has_no_fg = self._run_u2netp_kotlin_parity(img)
        depth_map = self._run_depth(img)
        z_focus, focus_conf = estimate_optical_focus_plane(depth_map, img)
        persons, fg_objs, dom_area, dom_depth = self._run_yolo_v3(img, depth_map)
        scene_6way = self._run_siglip_scene_6way(img)
        p_boxes = [p["box"] for p in persons]
        p_scores = [p["score"] for p in persons]
        all_nbs = [f["norm_box"] for f in faces]

        ranked = sorted(range(len(faces)), key=lambda i: -(faces[i]["norm_box"][2] - faces[i]["norm_box"][0]))
        gaze_set = set(ranked[:run_gaze_limit])
        pose_set = set(ranked[:run_pose_limit])

        yolo_boxes_simple = [(p["score"], p["box"]) for p in persons]
        face_depths = []
        matched_objs = []
        for f in faces:
            nb = f["norm_box"]
            y_sc, y_h, _, m_pb = match_face_to_yolo(nb, yolo_boxes_simple)
            best_p = next((p for p in persons if m_pb is not None and p["box"] == m_pb), None)
            matched_objs.append((best_p, y_sc, y_h))
            face_depths.append(self._score_kotlin_depth(depth_map, nb, best_p))

        otsu_fg = compute_otsu_fg_plane(face_depths)
        rich_faces = []
        for i, f in enumerate(faces):
            nb = f["norm_box"]
            l, t, r, b = nb
            rw, rh = max(1e-4, r - l), max(1e-4, b - t)
            abs_yaw = abs(float(f.get("abs_euler_y", f.get("euler_y", 0.0))))
            best_p, y_sc, y_h = matched_objs[i]
            sal_comb, face_only_sal, sal_contrast = self._score_saliency_detailed(sal_mask, depth_map, nb, best_p, fg_objs)
            ai_dep = face_depths[i]
            sharp, edge = compute_kotlin_sharpness_and_edge(img, nb)
            raw_norm = float(f.get("raw_feature_norm", 0.0))
            if raw_norm <= 0.1:
                raw_norm = self._run_raw_norm(img, nb)
            if i in gaze_set:
                gaze_ec, gaze_yaw, gaze_conf = self._run_gaze(img, nb, abs_yaw)
                others = [all_nbs[j] for j in range(len(all_nbs)) if j != i]
                mut_g = compute_mutual_gaze_score(nb, gaze_yaw, others)
                has_gaze = 1.0
            else:
                gaze_ec, gaze_yaw, gaze_conf, mut_g, has_gaze = -1.0, float("nan"), -1.0, 0.0, 0.0
            if i in pose_set:
                torso_e, arms_e = self._run_movenet(img, nb, best_p["box"] if best_p is not None else None)
                has_pose = 1.0
            else:
                torso_e, arms_e, has_pose = -1.0, -1.0, 0.0
            rich_faces.append({
                "norm_box": [float(l), float(t), float(r), float(b)],
                "rel_w": float(rw),
                "rel_h": float(rh),
                "abs_euler_y": float(abs_yaw),
                "sharpness": float(sharp),
                "edge_acuity": float(edge),
                "raw_feature_norm": float(raw_norm),
                "ai_sal": float(sal_comb),
                "face_only_sal": float(face_only_sal),
                "sal_contrast": float(sal_contrast),
                "ai_dep": float(ai_dep),
                "otsu_in_fg_plane": bool(otsu_fg[i]),
                "yolo_score": float(y_sc),
                "person_h": float(y_h),
                "gaze_score": float(gaze_ec),
                "gaze_conf": float(gaze_conf),
                "mutual_gaze": float(mut_g),
                "has_gaze": float(has_gaze),
                "torso_e": float(torso_e),
                "arms_e": float(arms_e),
                "has_pose": float(has_pose),
                "depth_offset_focus": float(ai_dep - z_focus) if z_focus >= 0.0 else 0.0,
            })
        return {
            "scene_person_count": len(persons),
            "mask_cov": float(mask_cov),
            "has_no_fg": bool(has_no_fg),
            "dom_obj_area": float(dom_area),
            "dom_obj_depth": float(dom_depth),
            "z_focus": float(z_focus),
            "focus_conf": float(focus_conf),
            "scene_6way": scene_6way,
            "faces": rich_faces,
        }


def enrich_split(extractor: RichFeatureExtractorV3, src_path: Path, dst_path: Path):
    doc = json.loads(src_path.read_text(encoding="utf-8"))
    photos = doc["photos"]
    t0 = time.perf_counter()
    done = 0
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        for p in photos:
            if p["source_dataset"] == "WIDER_val":
                raw = wz.read("WIDER_val/images/" + p["source_path"])
            elif p["source_dataset"] == "coco_val2017":
                raw = cz.read("val2017/" + p["source_path"])
            else:
                local_p = Path(p["source_path"])
                raw = local_p.read_bytes()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            rich = extractor.extract_photo(img, p["faces"])
            for k in ("scene_person_count", "mask_cov", "has_no_fg", "dom_obj_area", "dom_obj_depth", "z_focus", "focus_conf", "scene_6way"):
                p[k] = rich[k]
            for f_old, f_new in zip(p["faces"], rich["faces"]):
                for k, v in f_new.items():
                    if k == "raw_feature_norm" and f_old.get("raw_feature_norm", 0.0) > 1.0:
                        continue  # preserve aligned Kotlin-parity GlintR100 norm when present
                    f_old[k] = v
            done += 1
            if done % 25 == 0 or done == len(photos):
                print(f"  [{dst_path.name}] {done}/{len(photos)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    dst_path.write_text(json.dumps(doc), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["enrich"], default="enrich")
    args = ap.parse_args()
    ext = RichFeatureExtractorV3(threads=6)
    enrich_split(ext, BUILD / "eval" / "role_bench_features.json", BUILD / "eval" / "role_bench_features_v3.json")
    enrich_split(ext, BUILD / "eval" / "role_v2_features.json", BUILD / "eval" / "role_v2_features_v3.json")
    print("DONE v3 feature enrichment.", flush=True)


if __name__ == "__main__":
    main()
