"""Extract all exact on-device model signals + candidate floor-proof features
(U2-Net-P, DepthAnything V2, YOLO11m-seg, GlintR100, SigLIP 2 photo+crop, RMBG-1.4)
for the locked 72-photo role benchmark + hotel-steps + legacy 9 scenes.

Note: Pure feature extraction ONLY. Does NOT inspect dev/holdout splits differently or tune anything.
"""
import io
import json
import math
import os
import random
import struct
import sys
import time
import unicodedata
import zipfile
from collections import deque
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
LABELS_PATH = ROOT / "tools" / "role_benchmark_labels.json"
OUT_FEATURES = BUILD / "eval" / "role_bench_features.json"
OUT_SIGLIP_NPZ = BUILD / "eval" / "role_bench_siglip.npz"
HOTEL_IMG = Path(r"C:\Users\corne\.gemini\antigravity\brain\e55bae89-0298-4579-814e-49ca1372229d\.user_uploaded\media_1797279880472_c38b2dce.jpg")

sys.path.insert(0, str((ROOT / "tools").resolve()))
from build_role_benchmark import ScrfdProposer
from benchmark_face_detection import annotations as wider_annotations

# Exact prompt banks from SemanticSearchEngine.kt
GROUP_ROLE_POSITIVE_PROMPTS = [
    "this is a photo of the main person posing for the camera.",
    "this is a photo of a foreground subject in a group photo.",
    "this is a photo of a friend or family member posing in the main group.",
    "this is a photo of a person sitting at the main table posing for the photo.",
    "this is a photo of a person smiling and posing with friends or family.",
]
GROUP_ROLE_NEGATIVE_PROMPTS = [
    "this is a photo of a random stranger in the background.",
    "this is a photo of a distant bystander or spectator behind the main subjects.",
    "this is a photo of an unrelated passerby in the background crowd.",
    "this is a photo of a face printed on a poster or advertisement.",
    "this is a photo of an unrelated person walking by in the distance.",
]
INCIDENTAL_BYSTANDER_SCENE_PROMPTS = [
    "this is a wide photo of a famous monument, building, or architecture with tourists or passersby.",
    "this is a street view, city plaza, or sightseeing landscape where small people are incidental bystanders.",
    "this is a travel scenery or architecture photo not focused on any person's face.",
]
PEOPLE_SUBJECT_SCENE_PROMPTS = [
    "this is a portrait or close-up photo of a person posing for the camera.",
    "this is a group photo of friends, family, or teammates posing together.",
    "this is a photo where people in the foreground are the main subject.",
]

# Strictly parallel 6-way whole-photo scene prompt banks (0 ms vision cost)
SCENE_6WAY_PROMPTS = {
    "scenePosedGroup": [
        "this is a photo of a posed group portrait of family, friends, or teammates looking at the camera.",
        "this is a photo of people gathered together in rows posing for a group picture.",
        "this is a photo of people sitting or standing around a table or event posing together.",
    ],
    "sceneCandidGroup": [
        "this is a photo of a small group of friends, players, or participants interacting together.",
        "this is a photo of an athletic team, band, or wedding party during an event.",
    ],
    "scenePortraitFg": [
        "this is a photo of one or two foreground people posing clearly for the camera.",
        "this is a close-up portrait photo focused on one or two main people.",
    ],
    "sceneIncidentalScenic": [
        "this is a wide photo of a famous monument, building, or street scene with incidental passersby.",
        "this is a photo where an animal, vehicle, food, or object in the foreground is the main subject.",
        "this is a travel scenery, street traffic, or architecture photo not focused on a group of people.",
    ],
    "sceneDenseCrowd": [
        "this is a photo of a huge crowd, street demonstration, festival, or packed audience.",
        "this is a wide shot of many people marching, protesting, or watching an event.",
    ],
    "scenePrintedDepiction": [
        "this is a photo of a printed poster, flyer, schedule graphic, mural, or storefront advertisement.",
        "this is a photo of printed faces on signs, banners, walls, or a graphic design collage.",
    ],
}


class GemmaSentencePieceTokenizer:
    def __init__(self, model_path: Path):
        data = model_path.read_bytes()
        n = len(data)
        pos = 0

        def read_varint(end_limit):
            nonlocal pos
            res = 0
            shift = 0
            while pos < end_limit:
                b = data[pos]
                pos += 1
                res |= (b & 0x7F) << shift
                if (b & 0x80) == 0:
                    return res
                shift += 7
                if shift >= 64:
                    break
            return res

        self.piece_to_id = {}
        self.piece_to_score = {}
        self.byte_ids = [3] * 256
        idx = 0
        while pos < n:
            tag = read_varint(n)
            field = tag >> 3
            wire = tag & 7
            if wire == 0:
                read_varint(n)
            elif wire == 1:
                pos = min(n, pos + 8)
            elif wire == 5:
                pos = min(n, pos + 4)
            elif wire == 2:
                ln = read_varint(n)
                end = min(n, pos + ln)
                if field == 1:
                    p_str, p_score, p_type = "", 0.0, 1
                    while pos < end:
                        stag = read_varint(end)
                        sf, sw = stag >> 3, stag & 7
                        if sw == 2 and sf == 1:
                            sl = read_varint(end)
                            send = min(end, pos + sl)
                            p_str = data[pos:send].decode("utf-8", errors="replace")
                            pos = send
                        elif sw == 5 and sf == 2:
                            p_score = struct.unpack("<f", data[pos:pos + 4])[0] if pos + 4 <= end else 0.0
                            pos = min(end, pos + 4)
                        elif sw == 0 and sf == 3:
                            p_type = read_varint(end)
                        elif sw == 0:
                            read_varint(end)
                        elif sw == 1:
                            pos = min(end, pos + 8)
                        elif sw == 5:
                            pos = min(end, pos + 4)
                        elif sw == 2:
                            sl = read_varint(end)
                            pos = min(end, pos + sl)
                        else:
                            pos = end
                    if p_type == 6 and len(p_str) == 6 and p_str.startswith("<0x") and p_str.endswith(">"):
                        try:
                            self.byte_ids[int(p_str[3:5], 16)] = idx
                        except ValueError:
                            pass
                    if p_str:
                        self.piece_to_id[p_str] = idx
                        if p_type == 1:
                            self.piece_to_score[p_str] = p_score
                    idx += 1
                pos = end
            else:
                break

    def tokenize(self, raw_text: str, max_length: int = 64) -> np.ndarray:
        cleaned = " ".join(unicodedata.normalize("NFC", raw_text).strip().lower().split())
        ids = np.zeros(max_length, dtype=np.int64)
        if not cleaned:
            ids[0] = 1
            return ids
        symbols = list(cleaned.replace(" ", "\u2581"))
        while len(symbols) > 1:
            best_score = -1e30
            best_idx = -1
            for i in range(len(symbols) - 1):
                merged = symbols[i] + symbols[i + 1]
                sc = self.piece_to_score.get(merged)
                if sc is not None and sc > best_score:
                    best_score = sc
                    best_idx = i
            if best_idx < 0:
                break
            symbols[best_idx] = symbols[best_idx] + symbols[best_idx + 1]
            del symbols[best_idx + 1]
        pos = 0
        limit = max_length - 1
        for sym in symbols:
            if pos >= limit:
                break
            tid = self.piece_to_id.get(sym)
            if tid is not None:
                ids[pos] = tid
                pos += 1
            else:
                for b in sym.encode("utf-8"):
                    if pos >= limit:
                        break
                    ids[pos] = self.byte_ids[b]
                    pos += 1
        ids[min(pos, max_length - 1)] = 1
        return ids


def make_ort(path: Path, threads: int = 4):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def visual_quality(img: Image.Image, box):
    W, H = img.size
    l, t, r, b = box
    bw, bh = r - l, b - t
    x0 = max(0, min(W - 1, int(l + bw * 0.14)))
    y0 = max(0, min(H - 1, int(t + bh * 0.14)))
    x1 = max(x0 + 1, min(W, int(r - bw * 0.14)))
    y1 = max(y0 + 1, min(H, int(b - bh * 0.14)))
    crop = img.crop((x0, y0, x1, y1))
    rw, rh = crop.size
    m = max(rw, rh)
    if m > 48:
        sc = 48.0 / m
        crop = crop.resize((max(8, min(48, round(rw * sc))), max(8, min(48, round(rh * sc)))), Image.Resampling.BOX)
    arr = np.asarray(crop, dtype=np.float32)
    if arr.shape[0] < 6 or arr.shape[1] < 6:
        return dict(sharp=0.0, contrast=0.0, edge=0.0, minAx=0.0, maxAx=0.0)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    contrast = float(np.sqrt(max(0.0, float((luma * luma).mean() - luma.mean() ** 2))))
    lap = -4.0 * luma[1:-1, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:] + luma[:-2, 1:-1] + luma[2:, 1:-1]
    sharp = float(np.sqrt(max(0.0, float((lap * lap).mean() - lap.mean() ** 2))))
    gx = (luma[:-2, 2:] + 2.0 * luma[1:-1, 2:] + luma[2:, 2:]) - (luma[:-2, :-2] + 2.0 * luma[1:-1, :-2] + luma[2:, :-2])
    gy = (luma[2:, :-2] + 2.0 * luma[2:, 1:-1] + luma[2:, 2:]) - (luma[:-2, :-2] + 2.0 * luma[:-2, 1:-1] + luma[:-2, 2:])
    sobel = np.hypot(gx, gy) * 0.25
    gxa, gya = np.abs(gx) * 0.25, np.abs(gy) * 0.25
    cnt = sobel.size
    p90 = max(0, min(cnt - 1, int((cnt - 1) * 0.90)))
    edge = float(np.sort(sobel.ravel())[p90])
    gx90 = float(np.sort(gxa.ravel())[p90])
    gy90 = float(np.sort(gya.ravel())[p90])
    return dict(sharp=sharp, contrast=contrast, edge=edge, minAx=min(gx90, gy90), maxAx=max(gx90, gy90))


# Exact ArcFace 112x112 5-point similarity alignment
ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64)


def glint_norm(sess, img: Image.Image, pts):
    src = np.asarray(pts, dtype=np.float64)
    # Solve 2D similarity transform (scale, rot, tx, ty) least squares
    src_m = src.mean(axis=0)
    dst_m = ARCFACE_DST.mean(axis=0)
    sc = src - src_m
    dc = ARCFACE_DST - dst_m
    denom = float((sc * sc).sum())
    if denom < 1e-6:
        return 0.0
    a = float((sc * dc).sum()) / denom
    b = float((sc[:, 0] * dc[:, 1] - sc[:, 1] * dc[:, 0]).sum()) / denom
    scale_sq = a * a + b * b
    if scale_sq < 1e-8:
        return 0.0
    # PIL AFFINE maps output (x, y) -> input (px, py) using inverse of M
    # M: [a, -b, tx; b, a, ty]
    tx = dst_m[0] - (a * src_m[0] - b * src_m[1])
    ty = dst_m[1] - (b * src_m[0] + a * src_m[1])
    inv_a = a / scale_sq
    inv_b = b / scale_sq
    ia0 = inv_a
    ib0 = inv_b
    ic0 = -(inv_a * tx + inv_b * ty)
    id0 = -inv_b
    ie0 = inv_a
    if0 = -(-inv_b * tx + inv_a * ty)
    crop = img.transform((112, 112), Image.Transform.AFFINE, (ia0, ib0, ic0, id0, ie0, if0), resample=Image.Resampling.BILINEAR)
    arr = ((np.asarray(crop, dtype=np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    emb = sess.run(None, {sess.get_inputs()[0].name: arr})[0][0]
    return float(np.linalg.norm(emb))


def run_u2netp(sess, img: Image.Image):
    rs = img.resize((320, 320), Image.Resampling.BILINEAR)
    arr = (np.asarray(rs, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    raw = sess.run(None, {sess.get_inputs()[0].name: arr.transpose(2, 0, 1)[None]})[0][0, 0]
    mn, mx = float(raw.min()), float(raw.max())
    span = mx - mn
    if span < 0.05 or mx < 0.28:
        return np.zeros((320, 320), dtype=np.float32), True, 0.0
    norm = np.clip((raw - mn) / span, 0.0, 1.0)
    fg_frac = float((norm >= 0.50).mean())
    return norm, False, fg_frac


def rect_mean(mat, l, t, r, b):
    mh, mw = mat.shape
    x0 = max(0, min(mw - 1, int(l * mw)))
    y0 = max(0, min(mh - 1, int(t * mh)))
    x1 = max(x0 + 1, min(mw, int(r * mw)))
    y1 = max(y0 + 1, min(mh, int(b * mh)))
    return float(mat[y0:y1, x0:x1].mean())


def score_saliency_features(mask, has_no_fg, norm_boxes):
    if has_no_fg:
        n = len(norm_boxes)
        return [
            dict(sal=0.0, face_sal=0.0, torso_sal=0.0, sal_contrast=0.0, sal_conn=False)
            for _ in range(n)
        ]
    mh, mw = mask.shape
    # Connected components of mask >= 0.35 (320x320 downsample to 80x80 for fast exact BFS parity)
    small = mask.reshape(80, 4, 80, 4).mean(axis=(1, 3))
    fg_bin = small >= 0.35
    comp = np.zeros((80, 80), dtype=np.int32)
    cid = 0
    for y in range(80):
        for x in range(80):
            if fg_bin[y, x] and comp[y, x] == 0:
                cid += 1
                q = deque([(y, x)])
                comp[y, x] = cid
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < 80 and 0 <= nx < 80 and fg_bin[ny, nx] and comp[ny, nx] == 0:
                            comp[ny, nx] = cid
                            q.append((ny, nx))

    per_face = []
    for l, t, r, b in norm_boxes:
        fm = rect_mean(mask, l, t, r, b)
        bw, bh = r - l, b - t
        tt, tb = b, min(1.0, b + bh * 2.2)
        tm = rect_mean(mask, max(0.0, l - bw * 0.4), max(0.0, tt), min(1.0, r + bw * 0.4), tb) if (tb - tt >= 0.02) else fm
        tc = tm * 0.92 if fm >= 0.22 else min(tm * 0.45, fm * 2.0 + 0.08)
        sal = max(0.0, min(1.0, max(fm, tc)))

        # Ring local contrast around 2.5x expanded box minus inner face+upper torso
        ex_l, ex_t = max(0.0, l - bw * 0.9), max(0.0, t - bh * 0.6)
        ex_r, ex_b = min(1.0, r + bw * 0.9), min(1.0, b + bh * 0.9)
        ox0, oy0 = max(0, min(mw - 1, int(ex_l * mw))), max(0, min(mh - 1, int(ex_t * mh)))
        ox1, oy1 = max(ox0 + 1, min(mw, int(ex_r * mw))), max(oy0 + 1, min(mh, int(ex_b * mh)))
        ix0, iy0 = max(0, min(mw - 1, int(l * mw))), max(0, min(mh - 1, int(t * mh)))
        ix1, iy1 = max(ix0 + 1, min(mw, int(r * mw))), max(iy0 + 1, min(mh, int(b * mh)))
        outer_area = max(1, (ox1 - ox0) * (oy1 - oy0))
        inner_area = max(1, (ix1 - ix0) * (iy1 - iy0))
        ring_area = outer_area - inner_area
        if ring_area >= 4:
            ring_sum = float(mask[oy0:oy1, ox0:ox1].sum()) - float(mask[iy0:iy1, ix0:ix1].sum())
            ring_mean = ring_sum / ring_area
        else:
            ring_mean = fm
        # Component IDs overlapping face or upper torso
        sx0, sy0 = max(0, min(79, int(l * 80))), max(0, min(79, int(t * 80)))
        sx1, sy1 = max(sx0 + 1, min(80, int(r * 80))), max(sy0 + 1, min(80, int(min(1.0, b + bh * 1.4) * 80)))
        patch = comp[sy0:sy1, sx0:sx1]
        cids = set(int(v) for v in patch[patch > 0])
        per_face.append(dict(
            sal=float(sal),
            face_sal=float(fm),
            torso_sal=float(tm),
            sal_contrast=float(fm - ring_mean),
            cids=cids,
        ))

    if per_face:
        best_i = max(range(len(per_face)), key=lambda i: (per_face[i]["sal"], (norm_boxes[i][2] - norm_boxes[i][0])))
        anchor_cids = per_face[best_i]["cids"] if per_face[best_i]["sal"] >= 0.45 else set()
        for item in per_face:
            cids = item.pop("cids")
            item["sal_conn"] = bool(anchor_cids and (cids & anchor_cids))
    return per_face


def run_depth(sess, img: Image.Image):
    rs = img.resize((252, 252), Image.Resampling.BILINEAR)
    arr = (np.asarray(rs, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    raw = sess.run(None, {sess.get_inputs()[0].name: arr.transpose(2, 0, 1)[None]})[0][0]
    p2, p98 = float(np.quantile(raw, 0.02)), float(np.quantile(raw, 0.98))
    span = p98 - p2
    if span < 1e-4:
        return np.zeros_like(raw, dtype=np.float32)
    return np.clip((raw - p2) / span, 0.0, 1.0)


def score_depth(dmap, norm_box):
    dh, dw = dmap.shape
    l, t, r, b = norm_box
    def qrect(x0f, y0f, x1f, y1f, q=0.65):
        x0 = max(0, min(dw - 1, int(x0f * dw)))
        y0 = max(0, min(dh - 1, int(y0f * dh)))
        x1 = max(x0 + 1, min(dw, int(x1f * dw)))
        y1 = max(y0 + 1, min(dh, int(y1f * dh)))
        return float(np.quantile(dmap[y0:y1, x0:x1], q))
    fd = qrect(l, t, r, b, 0.65)
    bw, bh = r - l, b - t
    tt, tb = b, min(1.0, b + bh * 1.8)
    td = qrect(max(0.0, l - bw * 0.25), tt, min(1.0, r + bw * 0.25), tb, 0.65) if (tb - tt >= 0.02) else fd
    return max(0.0, min(1.0, max(fd, min(td, fd + 0.12)))), fd


def estimate_salient_fg_depth(dmap, sal_mask):
    dh, dw = dmap.shape
    sh, sw = sal_mask.shape
    samples = []
    for gy in range(48):
        v = (gy + 0.5) / 48.0
        sy = min(sh - 1, int(v * (sh - 1)))
        dy = min(dh - 1, int(v * (dh - 1)))
        for gx in range(48):
            u = (gx + 0.5) / 48.0
            sx = min(sw - 1, int(u * (sw - 1)))
            if sal_mask[sy, sx] >= 0.55:
                dx = min(dw - 1, int(u * (dw - 1)))
                samples.append(float(dmap[dy, dx]))
    if len(samples) < 12:
        return -1.0
    samples.sort()
    return samples[int((len(samples) - 1) * 0.65)]


class YoloSceneAnalyzer:
    def __init__(self, path: Path):
        self.interp = Interpreter(model_path=str(path), num_threads=4)
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        outs = self.interp.get_output_details()
        self.out_by_shape = {tuple(o["shape"]): o for o in outs}
        self.box_det = self.out_by_shape[(1, 4, 8400)]
        self.scr_det = self.out_by_shape[(1, 80, 8400)]

    def analyze(self, img: Image.Image):
        W, H = img.size
        size = 640
        scale = size / max(W, H)
        dw, dh = max(1, round(W * scale)), max(1, round(H * scale))
        ox, oy = (size - dw) // 2, (size - dh) // 2
        frame = np.full((size, size, 3), 114, dtype=np.uint8)
        frame[oy:oy + dh, ox:ox + dw] = np.asarray(img.resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.uint8)
        self.interp.set_tensor(self.in_det["index"], frame[None])
        self.interp.invoke()

        b_q = self.interp.get_tensor(self.box_det["index"])[0]
        s_q = self.interp.get_tensor(self.scr_det["index"])[0]
        bs, bz = self.box_det["quantization"]
        ss, sz = self.scr_det["quantization"]
        boxes_f = (b_q.astype(np.float32) - bz) * bs
        scores_f = (s_q.astype(np.float32) - sz) * ss
        if boxes_f.max() > 2.0:
            boxes_f /= float(size)

        def decode_class(cls_id, min_s):
            idx = np.flatnonzero(scores_f[cls_id] >= min_s)
            raw = []
            for a in idx:
                cx, cy, bw, bh = boxes_f[:, int(a)]
                if bw < 0.02 or bh < 0.02:
                    continue
                l = max(0.0, min(1.0, ((cx - bw * 0.5) * size - ox) / dw))
                t = max(0.0, min(1.0, ((cy - bh * 0.5) * size - oy) / dh))
                r = max(0.0, min(1.0, ((cx + bw * 0.5) * size - ox) / dw))
                b = max(0.0, min(1.0, ((cy + bh * 0.5) * size - oy) / dh))
                if (r - l) < 0.03 or (b - t) < 0.03:
                    continue
                raw.append((float(scores_f[cls_id, int(a)]), [l, t, r, b]))
            raw.sort(key=lambda x: -x[0])
            kept = []
            for sc, bx in raw:
                if kept:
                    inter = max(0.0, min(bx[2], kept_arr[:, 2]) - max(bx[0], kept_arr[:, 0])) if False else None
                    bx_arr = np.asarray(bx, dtype=np.float32)
                    k_arr = np.asarray([k[1] for k in kept], dtype=np.float32)
                    wh = np.maximum(0.0, np.minimum(bx_arr[2:], k_arr[:, 2:]) - np.maximum(bx_arr[:2], k_arr[:, :2]))
                    inter_a = wh[:, 0] * wh[:, 1]
                    a1 = (bx[2] - bx[0]) * (bx[3] - bx[1])
                    a2 = (k_arr[:, 2] - k_arr[:, 0]) * (k_arr[:, 3] - k_arr[:, 1])
                    if float((inter_a / np.maximum(1e-6, a1 + a2 - inter_a)).max()) >= 0.50:
                        continue
                kept.append((sc, bx))
                if len(kept) >= 24:
                    break
            return kept

        persons = decode_class(0, 0.24)
        # Collect non-person foreground objects (animals + vehicles + furniture/props)
        non_person = []
        max_non_cls = scores_f[1:].max(axis=0)
        for a in np.flatnonzero(max_non_cls >= 0.35):
            cls_id = int(np.argmax(scores_f[1:, int(a)])) + 1
            sc = float(scores_f[cls_id, int(a)])
            cx, cy, bw, bh = boxes_f[:, int(a)]
            l = max(0.0, min(1.0, ((cx - bw * 0.5) * size - ox) / dw))
            t = max(0.0, min(1.0, ((cy - bh * 0.5) * size - oy) / dh))
            r = max(0.0, min(1.0, ((cx + bw * 0.5) * size - ox) / dw))
            b = max(0.0, min(1.0, ((cy + bh * 0.5) * size - oy) / dh))
            if (r - l) >= 0.08 and (b - t) >= 0.08:
                non_person.append((cls_id, sc, [l, t, r, b]))
        return persons, non_person


def match_face_to_yolo(face_box, persons):
    fl, ft, fr, fb = face_box
    fw, fh = max(1e-4, fr - fl), max(1e-4, fb - ft)
    fcx, fcy = 0.5 * (fl + fr), 0.5 * (ft + fb)
    fa = max(1e-6, fw * fh)

    def head_matches(pb):
        pl, pt, pr, pb_ = pb
        pw, ph = pr - pl, pb_ - pt
        closeup = fa >= (pw * ph) * 0.12
        horiz = pw > ph * 1.15
        hl = max(0.0, pl - pw * 0.10)
        hr = min(1.0, pr + pw * 0.10)
        ht = max(0.0, pt - ph * 0.10)
        hb = min(1.0, (pb_ + ph * 0.10) if (closeup or horiz) else (pt + ph * 0.56))
        if hl <= fcx <= hr and ht <= fcy <= hb:
            return True
        inter = max(0.0, min(fr, hr) - max(fl, hl)) * max(0.0, min(fb, hb) - max(ft, ht))
        return (inter / fa) >= 0.55

    best_score = 0.0
    best_rank = 0.0
    best_person = None
    for sc, pb in persons:
        if not head_matches(pb):
            continue
        if sc > best_score:
            best_score = sc
        pl, pt, pr, pb_ = pb
        pw, ph = max(1e-4, pr - pl), max(1e-4, pb_ - pt)
        horiz = pw > ph * 1.15
        hr = ph / fh
        if not horiz and hr > 15.5:
            continue
        wr = pw / fw
        pcx = 0.5 * (pl + pr)
        dx_norm = abs(fcx - pcx) / pw
        x_fit = 0.25 if not (pl <= fcx <= pr) else max(0.35, min(1.0, 1.0 - dx_norm * 1.15))
        if horiz or hr <= 3.5:
            y_fit = 1.0
        else:
            y_rel = (fcy - pt) / ph
            base_y = 0.35 if y_rel < 0 else (1.0 if y_rel <= 0.24 else (0.80 if y_rel <= 0.38 else 0.50))
            y_fit = base_y * 0.45 if ft < pt - fh * 0.25 else base_y
        if horiz:
            scale_fit = 1.0
        else:
            hf = 1.0 if hr <= 10.5 else (0.75 if hr <= 13.0 else 0.45)
            scale_fit = hf * 0.55 if wr > 7.5 else hf
        rank = sc * x_fit * y_fit * scale_fit * (0.85 + 0.15 * min(1.0, ph))
        if rank > best_rank:
            best_rank = rank
            best_person = (sc, pb)
    if best_person is None:
        return best_score, 0.0, 0.0, None
    sc, pb = best_person
    return best_score, (pb[3] - pb[1]), (pb[2] - pb[0]) * (pb[3] - pb[1]), pb


def run_siglip_img(sess, inp_name, img: Image.Image):
    rs = img.resize((256, 256), Image.Resampling.BILINEAR)
    arr = (np.asarray(rs, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
    outs = sess.run(None, {inp_name: arr})
    vec = outs[1][0] if len(outs) > 1 else outs[0][0]
    nrm = float(np.linalg.norm(vec))
    return (vec / max(1e-6, nrm)).astype(np.float32)


def run_siglip_crop(sess, inp_name, img: Image.Image, norm_box, roll_deg: float):
    W, H = img.size
    l, t, r, b = norm_box
    bw, bh = (r - l) * W, (b - t) * H
    cx, cy = 0.5 * (l + r) * W, 0.5 * (t + b) * H
    s = max(bw, bh) * 3.5
    x0 = max(0, min(W - 2, int(cx - s * 0.5)))
    y0 = max(0, min(H - 2, int(cy - s * 0.38)))
    x1 = max(x0 + 2, min(W, int(cx + s * 0.5)))
    y1 = max(y0 + 2, min(H, int(cy + s * 0.62)))
    crop = img.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    aspect = max(cw / max(1, ch), ch / max(1, cw))
    if abs(roll_deg) >= 25.0:
        crop = crop.rotate(-roll_deg, resample=Image.Resampling.BILINEAR, fillcolor=(128, 128, 128))
    if aspect > 1.45:
        sc = 256.0 / max(cw, ch)
        dw, dh = max(2, min(256, int(cw * sc))), max(2, min(256, int(ch * sc)))
        can = Image.new("RGB", (256, 256), (128, 128, 128))
        can.paste(crop.resize((dw, dh), Image.Resampling.BILINEAR), ((256 - dw) // 2, (256 - dh) // 2))
        crop = can
    return run_siglip_img(sess, inp_name, crop)


def run_rmbg(sess, img: Image.Image, norm_boxes):
    t0 = time.perf_counter()
    rs = img.resize((1024, 1024), Image.Resampling.BILINEAR)
    arr = (np.asarray(rs, dtype=np.float32) / 255.0 - 0.5).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: arr})[0][0, 0]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    mn, mx = float(out.min()), float(out.max())
    span = mx - mn
    if span < 0.08 or mx < 0.32:
        norm = np.zeros((1024, 1024), dtype=np.float32)
        has_no_fg = True
    elif -0.02 <= mn <= 0.02 and 0.98 <= mx <= 1.02:
        norm = np.clip(out, 0.0, 1.0).astype(np.float32)
        has_no_fg = False
    else:
        eff_span = max(0.08, max(0.65, mx) - mn)
        norm = np.clip((out - mn) / eff_span, 0.0, 1.0).astype(np.float32)
        has_no_fg = False

    # Downsample to 320x320 for connected-component & fast scoring parity
    ds = norm.reshape(256, 4, 256, 4).mean(axis=(1, 3))
    fg_bin = ds >= 0.40
    comp = np.zeros((64, 64), dtype=np.int32)
    fg_bin64 = ds.reshape(64, 4, 64, 4).mean(axis=(1, 3)) >= 0.40
    cid = 0
    for y in range(64):
        for x in range(64):
            if fg_bin64[y, x] and comp[y, x] == 0:
                cid += 1
                q = deque([(y, x)])
                comp[y, x] = cid
                while q:
                    cy, cx = q.popleft()
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < 64 and 0 <= nx < 64 and fg_bin64[ny, nx] and comp[ny, nx] == 0:
                            comp[ny, nx] = cid
                            q.append((ny, nx))

    res = []
    for l, t, r, b in norm_boxes:
        if has_no_fg:
            res.append(dict(rmbg_face=0.0, rmbg_sal=0.0, rmbg_conn=False))
            continue
        fm = rect_mean(ds, l, t, r, b)
        bw, bh = r - l, b - t
        tt, tb = b, min(1.0, b + bh * 2.2)
        tm = rect_mean(ds, max(0.0, l - bw * 0.4), max(0.0, tt), min(1.0, r + bw * 0.4), tb) if (tb - tt >= 0.02) else fm
        tc = tm * 0.92 if fm >= 0.22 else min(tm * 0.45, fm * 2.0 + 0.08)
        sal = max(0.0, min(1.0, max(fm, tc)))
        sx0, sy0 = max(0, min(63, int(l * 64))), max(0, min(63, int(t * 64)))
        sx1, sy1 = max(sx0 + 1, min(64, int(r * 64))), max(sy0 + 1, min(64, int(min(1.0, b + bh * 1.4) * 64)))
        patch = comp[sy0:sy1, sx0:sx1]
        cids = set(int(v) for v in patch[patch > 0])
        res.append(dict(rmbg_face=float(fm), rmbg_sal=float(sal), cids=cids))
    if res and not has_no_fg:
        best_i = max(range(len(res)), key=lambda i: (res[i]["rmbg_sal"], (norm_boxes[i][2] - norm_boxes[i][0])))
        anchor_cids = res[best_i]["cids"] if res[best_i]["rmbg_sal"] >= 0.45 else set()
        for item in res:
            cids = item.pop("cids")
            item["rmbg_conn"] = bool(anchor_cids and (cids & anchor_cids))
    return res, dt_ms


def build_aux_records(proposer: ScrfdProposer):
    """Build hotel_steps + legacy9 records matching score_group_roles.py."""
    from score_group_roles import SCENES
    records = list(wider_annotations(BUILD))
    small = [r for r in records if 2 <= len(r[1]) <= 6]
    crowded = [r for r in records if 7 <= len(r[1]) <= 24]
    rng = random.Random(261213)
    rng.shuffle(small)
    rng.shuffle(crowded)
    grp_records = [r for pair in zip(small, crowded) for r in pair]

    aux = []
    # 1. Hotel steps photo (match 16 group members + 2 right-edge walkers by cx)
    im = Image.open(HOTEL_IMG).convert("RGB")
    dets = proposer.detect(im)
    W, H = im.size
    faces_h = []
    for d in dets:
        cx = 0.5 * (d["norm_box"][0] + d["norm_box"][2])
        lbl = "BYSTANDER" if cx >= 0.78 else "GROUP_MEMBER"
        faces_h.append({**d, "label": lbl})
    aux.append(dict(
        photo_id="HOTEL_STEPS",
        split="hotel_steps",
        category="hotel_steps",
        source_dataset="user_upload",
        source_path=str(HOTEL_IMG),
        width=W,
        height=H,
        scene_truth="POSED_GROUP",
        _pil=im,
        faces=faces_h,
    ))

    # 2. Legacy 9 scenes
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz:
        for idx, (folder, wanted, unwanted) in sorted(SCENES.items()):
            name, truth_boxes, _ = grp_records[idx]
            assert name.startswith(folder + "/")
            raw = wz.read("WIDER_val/images/" + name)
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            dets = proposer.detect(im)
            # Match dets to WIDER target boxes at IoU >= 0.45
            tb_norm = truth_boxes / np.array([im.width, im.height, im.width, im.height], dtype=np.float32)
            wanted_set = set(wanted)
            unwanted_set = set(unwanted)
            faces_l = []
            for d in dets:
                nb = np.asarray(d["norm_box"], dtype=np.float32)
                wh = np.maximum(0.0, np.minimum(nb[2:], tb_norm[:, 2:]) - np.maximum(nb[:2], tb_norm[:, :2]))
                inter = wh[:, 0] * wh[:, 1]
                a1 = (nb[2] - nb[0]) * (nb[3] - nb[1])
                a2 = (tb_norm[:, 2] - tb_norm[:, 0]) * (tb_norm[:, 3] - tb_norm[:, 1])
                ious = inter / np.maximum(1e-6, a1 + a2 - inter)
                best_j = int(np.argmax(ious)) if len(ious) else -1
                if best_j >= 0 and ious[best_j] >= 0.45:
                    if best_j in wanted_set:
                        lbl = "GROUP_MEMBER"
                    elif best_j in unwanted_set:
                        lbl = "BYSTANDER"
                    else:
                        lbl = "AMBIGUOUS"
                else:
                    lbl = "AMBIGUOUS"
                faces_l.append({**d, "label": lbl, "matched_wider_idx": best_j})
            aux.append(dict(
                photo_id=f"LEGACY_{idx:02d}",
                split="legacy9",
                category=folder,
                source_dataset="WIDER_val",
                source_path=name,
                width=im.width,
                height=im.height,
                scene_truth="LEGACY",
                _pil=im,
                faces=faces_l,
            ))
    return aux


def main():
    t_start = time.perf_counter()
    labels_doc = json.loads(LABELS_PATH.read_text(encoding="utf8"))
    photos = labels_doc["photos"]

    print("Loading on-device models...", flush=True)
    n_threads = min(8, os.cpu_count() or 4)
    proposer = ScrfdProposer(FLAGSHIP / "face_detection_scrfd_10g.onnx")
    u2_sess = make_ort(ASSETS / "subject_saliency_u2netp.onnx", threads=n_threads)
    depth_sess = make_ort(FLAGSHIP / "depth_anything_v2_vits_int8.onnx", threads=n_threads)
    glint_sess = make_ort(FLAGSHIP / "glintr100.onnx", threads=n_threads)
    yolo = YoloSceneAnalyzer(FLAGSHIP / "yolo11m-seg-int8.tflite")
    rmbg_sess = make_ort(FLAGSHIP / "rmbg_1_4_uint8.onnx", threads=n_threads)
    sig_vis = make_ort(FLAGSHIP / "siglip2_base_256_vision_int8.onnx", threads=n_threads)
    sig_txt = make_ort(FLAGSHIP / "siglip2_base_256_text_int8.onnx", threads=n_threads)
    tokenizer = GemmaSentencePieceTokenizer(FLAGSHIP / "siglip2_tokenizer.model")
    sig_vis_inp = sig_vis.get_inputs()[0].name
    sig_txt_inp = sig_txt.get_inputs()[0].name

    def encode_prompts(prompts):
        vecs = []
        for p in prompts:
            ids = tokenizer.tokenize(p)[None]
            outs = sig_txt.run(None, {sig_txt_inp: ids})
            v = outs[1][0] if len(outs) > 1 else outs[0][0]
            v = v / max(1e-6, float(np.linalg.norm(v)))
            vecs.append(v.astype(np.float32))
        return np.stack(vecs, axis=0)

    print("Encoding SigLIP 2 text prompt banks...", flush=True)
    role_pos_v = encode_prompts(GROUP_ROLE_POSITIVE_PROMPTS)
    role_neg_v = encode_prompts(GROUP_ROLE_NEGATIVE_PROMPTS)
    inc_v = encode_prompts(INCIDENTAL_BYSTANDER_SCENE_PROMPTS)
    ppl_v = encode_prompts(PEOPLE_SUBJECT_SCENE_PROMPTS)
    scene_6way_v = {k: encode_prompts(v) for k, v in SCENE_6WAY_PROMPTS.items()}

    aux_photos = build_aux_records(proposer)
    all_photos = photos + aux_photos

    out_records = []
    sig_photo_vecs = []
    sig_crop_vecs = []
    sig_crop_keys = []
    rmbg_times = []

    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cvz:
        for p_idx, p in enumerate(all_photos):
            if "_pil" in p:
                img = p["_pil"]
            elif p["source_dataset"] == "WIDER_val":
                img = Image.open(io.BytesIO(wz.read("WIDER_val/images/" + p["source_path"]))).convert("RGB")
            else:
                img = Image.open(io.BytesIO(cvz.read("val2017/" + p["source_path"]))).convert("RGB")

            W, H = img.size
            max_dim_px = float(max(W, H))
            norm_boxes = [f["norm_box"] for f in p["faces"]]

            # 1. U2-Net-P
            sal_mask, has_no_fg, mask_fg_cov = run_u2netp(u2_sess, img)
            sal_feats = score_saliency_features(sal_mask, has_no_fg, norm_boxes)

            # 2. DepthAnything V2
            dmap = run_depth(depth_sess, img)
            scene_fg_depth = estimate_salient_fg_depth(dmap, sal_mask) if not has_no_fg else -1.0

            # 3. YOLO11m-seg
            persons, non_persons = yolo.analyze(img)
            scene_person_count = len(persons)
            max_scene_ph = max((pb[3] - pb[1] for sc, pb in persons if sc >= 0.45), default=0.0)
            max_non_person_area = 0.0
            max_non_person_sal = 0.0
            for _, _, npb in non_persons:
                area = (npb[2] - npb[0]) * (npb[3] - npb[1])
                ns = 0.0 if has_no_fg else rect_mean(sal_mask, *npb)
                if ns >= 0.45 or area >= 0.15:
                    if area > max_non_person_area:
                        max_non_person_area = area
                    if ns > max_non_person_sal:
                        max_non_person_sal = ns

            # 4. Whole-photo SigLIP 2
            pvec = run_siglip_img(sig_vis, sig_vis_inp, img)
            sig_photo_vecs.append(pvec.astype(np.float16))
            inc_margin = float((inc_v @ pvec).mean() - (ppl_v @ pvec).mean())
            s6 = {k: float((mat @ pvec).mean()) for k, mat in scene_6way_v.items()}

            # 5. RMBG-1.4 (for Step 4 floor proof)
            rmbg_feats, rmbg_ms = run_rmbg(rmbg_sess, img, norm_boxes)
            rmbg_times.append(rmbg_ms)

            # 6. Per-face features
            face_recs = []
            max_detected_face_ph = 0.0
            for f in p["faces"]:
                _, _, _, mpb = match_face_to_yolo(f["norm_box"], persons)
                if mpb is not None:
                    max_detected_face_ph = max(max_detected_face_ph, mpb[3] - mpb[1])

            has_larger_non_face_fg_person = any(
                sc >= 0.50 and (pb[3] - pb[1]) >= 0.32 and (pb[3] - pb[1]) >= max_detected_face_ph * 1.55
                and not any(
                    (pb[0] - 0.02) <= 0.5 * (fb["norm_box"][0] + fb["norm_box"][2]) <= (pb[2] + 0.02)
                    and (pb[1] - 0.03) <= 0.5 * (fb["norm_box"][1] + fb["norm_box"][3]) <= (pb[1] + (pb[3] - pb[1]) * 0.48)
                    for fb in p["faces"]
                )
                for sc, pb in persons
            )

            for i, f in enumerate(p["faces"]):
                nb = f["norm_box"]
                bx = f["box"]
                vq = visual_quality(img, bx)
                raw_norm = glint_norm(glint_sess, img, f["pts"])
                ai_depth, face_only_depth = score_depth(dmap, nb)
                yolo_sc, matched_ph, matched_p_area, mpb = match_face_to_yolo(nb, persons)
                body_sal = (0.0 if (has_no_fg or mpb is None) else rect_mean(sal_mask, *mpb))

                cvec = run_siglip_crop(sig_vis, sig_vis_inp, img, nb, f["roll"])
                sig_crop_vecs.append(cvec.astype(np.float16))
                sig_crop_keys.append(f"{p['photo_id']}:{f['idx']}")
                role_margin = float((role_pos_v @ cvec).mean() - (role_neg_v @ cvec).mean())

                rw, rh = nb[2] - nb[0], nb[3] - nb[1]
                rel_max_dim = ((bx[2] - bx[0] + bx[3] - bx[1]) * 0.5) / max_dim_px
                min_side_px = min(bx[2] - bx[0], bx[3] - bx[1])

                face_recs.append({
                    "idx": f["idx"],
                    "label": f["label"],
                    "norm_box": [round(float(x), 6) for x in nb],
                    "scrfd_score": round(float(f["score"]), 5),
                    "euler_y": round(float(f["euler_y"]), 3),
                    "abs_euler_y": round(abs(float(f["euler_y"])), 3),
                    "roll": round(float(f["roll"]), 3),
                    "rel_w": round(float(rw), 6),
                    "rel_h": round(float(rh), 6),
                    "rel_max_dim": round(float(rel_max_dim), 6),
                    "min_side_px": round(float(min_side_px), 2),
                    "sharpness": round(vq["sharp"], 4),
                    "contrast": round(vq["contrast"], 4),
                    "edge_acuity": round(vq["edge"], 4),
                    "min_axis_edge": round(vq["minAx"], 4),
                    "max_axis_edge": round(vq["maxAx"], 4),
                    "raw_feature_norm": round(raw_norm, 4),
                    "ai_saliency": round(sal_feats[i]["sal"], 5),
                    "face_only_saliency": round(sal_feats[i]["face_sal"], 5),
                    "torso_only_saliency": round(sal_feats[i]["torso_sal"], 5),
                    "saliency_local_contrast": round(sal_feats[i]["sal_contrast"], 5),
                    "saliency_connected_to_anchor": sal_feats[i]["sal_conn"],
                    "ai_depth": round(ai_depth, 5),
                    "face_only_depth": round(face_only_depth, 5),
                    "yolo_person_score": round(yolo_sc, 5),
                    "matched_person_height": round(float(matched_ph), 5),
                    "matched_person_area": round(float(matched_p_area), 5),
                    "matched_person_body_saliency": round(float(body_sal), 5),
                    "role_margin": round(float(role_margin), 6),
                    "rmbg_face": round(float(rmbg_feats[i]["rmbg_face"]), 5),
                    "rmbg_sal": round(float(rmbg_feats[i]["rmbg_sal"]), 5),
                    "rmbg_conn": bool(rmbg_feats[i]["rmbg_conn"]),
                })

            out_records.append({
                "photo_id": p["photo_id"],
                "split": p["split"],
                "category": p["category"],
                "source_dataset": p["source_dataset"],
                "source_path": p["source_path"],
                "scene_truth": p["scene_truth"],
                "width": int(W),
                "height": int(H),
                "has_no_fg": bool(has_no_fg),
                "mask_fg_coverage": round(float(mask_fg_cov), 5),
                "scene_person_count": int(scene_person_count),
                "max_scene_person_height": round(float(max_scene_ph), 5),
                "scene_fg_depth": round(float(scene_fg_depth), 5),
                "has_larger_non_face_fg_person": bool(has_larger_non_face_fg_person),
                "max_non_person_fg_area": round(float(max_non_person_area), 5),
                "max_non_person_fg_sal": round(float(max_non_person_sal), 5),
                "incidental_scene_margin": round(float(inc_margin), 6),
                "scene_6way": {k: round(float(v), 6) for k, v in s6.items()},
                "faces": face_recs,
            })

            if (p_idx + 1) % 10 == 0 or (p_idx + 1) == len(all_photos):
                print(f"Processed {p_idx + 1}/{len(all_photos)} photos (mean RMBG {np.mean(rmbg_times):.0f} ms)...", flush=True)

    def _json_default(o):
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    OUT_FEATURES.write_text(json.dumps({"schema_version": 1, "photos": out_records}, indent=2, default=_json_default), encoding="utf8")
    np.savez_compressed(
        OUT_SIGLIP_NPZ,
        photo_ids=np.asarray([p["photo_id"] for p in out_records]),
        photo_vecs=np.stack(sig_photo_vecs, axis=0),
        crop_keys=np.asarray(sig_crop_keys),
        crop_vecs=np.stack(sig_crop_vecs, axis=0),
    )
    print(f"Done in {time.perf_counter() - t_start:.1f}s -> {OUT_FEATURES} & {OUT_SIGLIP_NPZ}")


if __name__ == "__main__":
    main()
