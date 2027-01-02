#!/usr/bin/env python3
"""
Automated Real-Photo Verification Benchmark for Lumina Gallery (v2.10.27+).

Runs the actual on-device neural models (YOLO11m-seg, SCRFD-10G, YuNet, RTMPose-M AP-10K,
OpenNoodle-B Q4) over previously tested real user photos to guarantee:
  1. Zero accuracy regression across all previously fixed edge cases:
     - Wide-angle sideways couple selfie (guy #1 + YuNet rotated +75° guy #2)
     - Overhead petted tuxedo cat (YOLO CAT + RTMPose rotated canonical alignment + OpenNoodle-B)
     - Upright cat (YOLO CAT + 0° RTMPose zero-retry fast path)
     - Two-subject painting scene (both foreground subjects detected)
     - Sinterklaas & parade portraits (foreground subject detected)
     - Back-of-head negative controls (no phantom upright faces)
     - Multi-person / mirror / rollercoaster scenes (foreground recall preserved)
  2. Quantified lossless compute savings from ScanPipelineOptimizer on real crowd
     and solo portrait photos (skipped tiny crowd deep-tile rescues, skipped extreme
     rotated YuNet passes, deferred solo-portrait Depth Anything V2 passes).

Usage:
  .\\build\\export-python\\python.exe tools/benchmark-real-photos.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None


DEFAULT_SEARCH_DIRS = [
    Path(r"C:\Users\corne\.gemini\antigravity\brain\0deb81a0-09ee-4558-a318-16eec38f72fd\.user_uploaded"),
    Path(r"C:\Users\corne\.gemini\antigravity\brain\0deb81a0-09ee-4558-a318-16eec38f72fd\scratch\live_monitor\verify_fixtures"),
    Path(r"C:\Users\corne\.gemini\antigravity\brain\0deb81a0-09ee-4558-a318-16eec38f72fd\scratch\live_monitor\photos"),
    Path(r"C:\Users\corne\.gemini\antigravity\brain\0deb81a0-09ee-4558-a318-16eec38f72fd\scratch\live_rebuild_v21019\photos"),
]

# COCO 80-class indices used by YOLO11m-seg
COCO_PERSON = 0
COCO_ANIMAL_IDS = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe"}


def make_ort_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def load_rgb(path: Path, max_side: int = 1920) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR)
    return im


def letterbox_rgb(im: Image.Image, size: int, fill: Tuple[int, int, int] = (114, 114, 114)):
    w, h = im.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (ox, oy))
    return canvas, ox, oy, nw, nh


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-8, area_a + area_b - inter)


def nms_boxes(boxes: List[Tuple[float, float, float, float, float]], iou_thr: float = 0.45):
    order = sorted(boxes, key=lambda x: x[4], reverse=True)
    kept = []
    for cand in order:
        if all(box_iou(cand, k) < iou_thr for k in kept):
            kept.append(cand)
    return kept


class Yolo11SegRunner:
    def __init__(self, model_path: Path):
        self.interp = Interpreter(model_path=str(model_path), num_threads=4)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        self.in_size = int(self.inp["shape"][1])

    def detect(self, im: Image.Image, person_thr: float = 0.32, animal_thr: float = 0.30):
        canvas, ox, oy, nw, nh = letterbox_rgb(im, self.in_size, fill=(114, 114, 114))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        q_scale, q_zp = self.inp.get("quantization", (0.0, 0))
        if self.inp["dtype"] == np.int8:
            inp_tensor = np.clip(np.round(arr / q_scale + q_zp), -128, 127).astype(np.int8)[None]
        elif self.inp["dtype"] == np.uint8:
            inp_tensor = np.clip(np.round(arr / q_scale + q_zp), 0, 255).astype(np.uint8)[None]
        else:
            inp_tensor = arr[None].astype(np.float32)

        self.interp.set_tensor(self.inp["index"], inp_tensor)
        self.interp.invoke()

        # Support both split outputs ([1,4,8400] + [1,80,8400]) and merged ([1,116,8400])
        coords = None
        cls_scores = None
        for od in self.outs:
            t = self.interp.get_tensor(od["index"])
            if len(t.shape) != 3:
                continue
            s, zp = od.get("quantization", (0.0, 0))
            if s and od["dtype"] in (np.int8, np.uint8):
                t = (t.astype(np.float32) - zp) * s
            else:
                t = t.astype(np.float32)
            mat = t[0]
            if mat.shape[0] < mat.shape[1]:
                mat = mat.T  # [8400, C]
            c = mat.shape[1]
            if c == 4:
                coords = mat
            elif c == 80:
                cls_scores = mat
            elif c >= 84:
                coords = mat[:, :4]
                cls_scores = mat[:, 4:84]
        assert coords is not None and cls_scores is not None, "YOLO box/class outputs not found"

        # Boxes in [0..1] or [0..in_size] depending on TFLite export
        scale_xy = float(self.in_size) if float(np.max(np.abs(coords[:, :2]))) <= 2.0 else 1.0

        def to_norm_box(cx, cy, bw, bh):
            x1 = (cx * scale_xy - bw * scale_xy * 0.5 - ox) / nw
            y1 = (cy * scale_xy - bh * scale_xy * 0.5 - oy) / nh
            x2 = (cx * scale_xy + bw * scale_xy * 0.5 - ox) / nw
            y2 = (cy * scale_xy + bh * scale_xy * 0.5 - oy) / nh
            return (max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1)), max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2)))

        person_raw = []
        p_scores = cls_scores[:, COCO_PERSON]
        for idx in np.flatnonzero(p_scores >= person_thr):
            b = to_norm_box(*coords[idx])
            if (b[2] - b[0]) >= 0.015 and (b[3] - b[1]) >= 0.015:
                person_raw.append((*b, float(p_scores[idx])))
        persons = nms_boxes(person_raw, iou_thr=0.50)

        animals = []
        for cid, cname in COCO_ANIMAL_IDS.items():
            a_scores = cls_scores[:, cid]
            a_raw = []
            for idx in np.flatnonzero(a_scores >= animal_thr):
                b = to_norm_box(*coords[idx])
                if (b[2] - b[0]) >= 0.02 and (b[3] - b[1]) >= 0.02:
                    a_raw.append((*b, float(a_scores[idx])))
            for k in nms_boxes(a_raw, iou_thr=0.45):
                animals.append((cname, *k))
        return persons, animals


class Scrfd10gRunner:
    def __init__(self, model_path: Path):
        self.sess = make_ort_session(model_path, threads=4)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def detect(self, im: Image.Image, score_thr: float = 0.50, size: int = 640):
        w, h = im.size
        canvas, ox, oy, nw, nh = letterbox_rgb(im, size, fill=(0, 0, 0))
        arr = (np.asarray(canvas, dtype=np.float32) - 127.5) / 128.0
        blob = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
        outs = self.sess.run(self.out_names, {self.in_name: blob})
        # Group by stride using number of anchors: 12800 (stride 8), 3200 (stride 16), 800 (stride 32)
        by_n: Dict[int, Dict[int, np.ndarray]] = {}
        for o in outs:
            arr2 = o.reshape(-1, o.shape[-1])
            by_n.setdefault(arr2.shape[0], {})[arr2.shape[1]] = arr2

        raw_boxes = []
        for stride in (8, 16, 32):
            grid = size // stride
            n_anchors = grid * grid * 2
            bucket = by_n.get(n_anchors)
            if not bucket or 1 not in bucket or 4 not in bucket:
                continue
            scores = bucket[1].ravel()
            ix = np.flatnonzero(scores >= score_thr)
            if ix.size == 0:
                continue
            deltas = bucket[4][ix] * stride
            cell_idx = ix // 2
            ax = (cell_idx % grid) * stride
            ay = (cell_idx // grid) * stride
            x1 = (ax - deltas[:, 0] - ox) / nw
            y1 = (ay - deltas[:, 1] - oy) / nh
            x2 = (ax + deltas[:, 2] - ox) / nw
            y2 = (ay + deltas[:, 3] - oy) / nh
            for k in range(ix.size):
                bx1, by1 = max(0.0, min(1.0, float(x1[k]))), max(0.0, min(1.0, float(y1[k])))
                bx2, by2 = max(0.0, min(1.0, float(x2[k]))), max(0.0, min(1.0, float(y2[k])))
                if bx2 > bx1 + 0.005 and by2 > by1 + 0.005:
                    raw_boxes.append((bx1, by1, bx2, by2, float(scores[ix[k]])))
        return nms_boxes(raw_boxes, iou_thr=0.40)


class YuNetRunner:
    def __init__(self, model_path: Path):
        self.sess = make_ort_session(model_path, threads=4)
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def detect(self, im: Image.Image, min_score: float = 0.65):
        canvas, ox, oy, nw, nh = letterbox_rgb(im, 640, fill=(0, 0, 0))
        arr = np.asarray(canvas, dtype=np.uint8)
        bgr = np.ascontiguousarray(arr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        out = dict(zip(self.out_names, self.sess.run(self.out_names, {"input": bgr})))
        raw_boxes = []
        for stride in (8, 16, 32):
            cols = 640 // stride
            score = np.sqrt(np.clip(out[f"cls_{stride}"].ravel(), 0, 1) * np.clip(out[f"obj_{stride}"].ravel(), 0, 1))
            ix = np.flatnonzero(score >= min_score)
            if ix.size == 0:
                continue
            raw = out[f"bbox_{stride}"][0, ix]
            cx = ((ix % cols) + raw[:, 0]) * stride
            cy = ((ix // cols) + raw[:, 1]) * stride
            hw = np.exp(raw[:, 2]) * (stride / 2.0)
            hh = np.exp(raw[:, 3]) * (stride / 2.0)
            for k in range(ix.size):
                x1 = max(0.0, min(1.0, float((cx[k] - hw[k] - ox) / nw)))
                y1 = max(0.0, min(1.0, float((cy[k] - hh[k] - oy) / nh)))
                x2 = max(0.0, min(1.0, float((cx[k] + hw[k] - ox) / nw)))
                y2 = max(0.0, min(1.0, float((cy[k] + hh[k] - oy) / nh)))
                if x2 > x1 + 0.01 and y2 > y1 + 0.01:
                    raw_boxes.append((x1, y1, x2, y2, float(score[ix[k]])))
        return nms_boxes(raw_boxes, iou_thr=0.35)


class RtmPosePetRunner:
    def __init__(self, model_path: Path):
        self.sess = make_ort_session(model_path, threads=4)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def infer_single(self, crop: Image.Image) -> Dict[str, float]:
        """Exact mirror of PetFaceAlignmentEngine.kt (256x256, 1.25x margin, PAD_GRAY=128, min(maxX,maxY))."""
        sw, sh = crop.size
        sz = 256
        scale = (sz / 1.25) / max(sw, sh)
        nw, nh = max(8, round(sw * scale)), max(8, round(sh * scale))
        dx, dy = (sz - nw) // 2, (sz - nh) // 2
        canvas = Image.new("RGB", (sz, sz), (128, 128, 128))
        canvas.paste(crop.resize((nw, nh), Image.Resampling.BILINEAR), (dx, dy))
        arr = np.asarray(canvas, dtype=np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        x = ((arr - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
        simcc_x, simcc_y = self.sess.run(self.out_names, {self.in_name: x})
        scores = {}
        for idx, name in ((0, "L_eye"), (1, "R_eye"), (2, "Nose"), (3, "Neck"), (4, "Tail")):
            vx = float(np.max(simcc_x[0, idx]))
            vy = float(np.max(simcc_y[0, idx]))
            scores[name] = min(vx, vy)
        return scores

    def detect_with_canonical_retry(self, crop: Image.Image):
        """Exact mirror of PetFaceAlignmentEngine.detectAndAlignFaceWithStatus (0.48 upright / 0.58 rotated 2-eye)."""
        s0 = self.infer_single(crop)
        has_eyes_0 = s0["L_eye"] >= 0.48 and s0["R_eye"] >= 0.48
        has_prof_0 = (s0["L_eye"] >= 0.48 or s0["R_eye"] >= 0.48) and s0["Nose"] >= 0.48
        if has_eyes_0 or has_prof_0:
            conf0 = (s0["L_eye"] + s0["R_eye"] + s0["Nose"]) / 3.0 if (has_eyes_0 and s0["Nose"] >= 0.48) else min(s0["L_eye"], s0["R_eye"])
            return 0, s0, conf0, False, True
        best_deg, best_s, best_conf, found = 0, s0, 0.0, False
        for deg in (180, 90, 270):
            rot = crop.rotate(-deg, expand=True)
            sc = self.infer_single(rot)
            both_eyes = sc["L_eye"] >= 0.48 and sc["R_eye"] >= 0.48
            if not both_eyes:
                continue
            conf = (sc["L_eye"] + sc["R_eye"] + sc["Nose"]) / 3.0 if sc["Nose"] >= 0.48 else min(sc["L_eye"], sc["R_eye"])
            if conf >= 0.58 and conf > best_conf:
                best_deg, best_s, best_conf, found = deg, sc, conf, True
                if conf >= 0.72:
                    break
        return best_deg, best_s, best_conf, True, found


class OpenNoodleRunner:
    def __init__(self, model_path: Path):
        self.sess = make_ort_session(model_path, threads=4)
        self.in_name = self.sess.get_inputs()[0].name

    def embed(self, crop: Image.Image) -> np.ndarray:
        canvas, _, _, _, _ = letterbox_rgb(crop, 224, fill=(124, 116, 104))
        x = (np.asarray(canvas, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        blob = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
        v = self.sess.run(None, {self.in_name: blob})[0][0].astype(np.float32)
        return v / max(1e-8, float(np.linalg.norm(v)))


def scan_pipeline_should_run_deep_head_tile(scene_p: int, tile_w: float, tile_h: float, tile_area: float, is_small_scenic: bool = False, force: bool = False) -> bool:
    if force or is_small_scenic:
        return True
    if scene_p >= 6 and tile_w < 0.22 and tile_h < 0.18 and tile_area < 0.032:
        return False
    return True


def scan_pipeline_should_run_extreme_yunet(scene_p: int, tile_area: float, min_px: int, is_small_scenic: bool = False, force: bool = False) -> bool:
    if is_small_scenic or min_px < 96:
        return False
    if force:
        return True
    if scene_p >= 5 and tile_area < 0.045:
        return False
    return True


def scan_pipeline_can_defer_solo_depth(gate1_count: int, scene_p: int, min_face_rel_w: float, solo_scrfd_conf: float) -> bool:
    return gate1_count == 1 and scene_p == 1 and min_face_rel_w >= 0.055 and solo_scrfd_conf >= 0.72


def find_photo(name: str, search_dirs: List[Path]) -> Optional[Path]:
    for d in search_dirs:
        p = d / name
        if p.is_file():
            return p
    return None


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    ms: float


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-photo verification benchmark for Lumina Gallery.")
    parser.add_argument("--photos-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    search_dirs = list(args.photos_dir) + DEFAULT_SEARCH_DIRS

    root = Path(__file__).resolve().parent.parent
    flagship = root / "app/src/main/flagship_assets"
    assets = root / "app/src/main/assets"

    t0 = time.perf_counter()
    yolo = Yolo11SegRunner(flagship / "yolo11m-seg-int8.tflite")
    scrfd = Scrfd10gRunner(flagship / "face_detection_scrfd_10g.onnx")
    yunet = YuNetRunner(assets / "face_detection_yunet_2023mar.onnx")
    rtmpose = RtmPosePetRunner(flagship / "pet_landmarks_rtmpose_m_ap10k_fp16.onnx")
    opennoodle = OpenNoodleRunner(flagship / "pet_embedder_open_noodle_base_q4.onnx")
    print(f"[INIT] Loaded 5 production models in {(time.perf_counter() - t0)*1000:.0f} ms\n")

    results: List[CheckResult] = []

    def record(name: str, passed: bool, detail: str, start_t: float):
        ms = (time.perf_counter() - start_t) * 1000.0
        results.append(CheckResult(name, passed, detail, ms))
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {name:44s} ({ms:6.0f} ms) | {detail}")

    # ── 1. Sideways wide-angle couple selfie (v2.10.25 regression check) ──────
    p = find_photo("media_1798805609740_d2e7cd00.jpg", search_dirs)
    if p:
        st = time.perf_counter()
        im = load_rgb(p)
        persons, _ = yolo.detect(im)
        faces = scrfd.detect(im, score_thr=0.50)
        # Off-center right-side couple tile mirroring SemanticSegmentationEngine
        w, h = im.size
        tile = im.crop((int(w * 0.42), int(h * 0.34), w, int(h * 0.68)))
        tile_area = (tile.width * tile.height) / float(w * h)
        allow_rot = scan_pipeline_should_run_extreme_yunet(len(persons), tile_area, min(tile.width, tile.height))
        rot_hits = yunet.detect(tile.rotate(-75, expand=True), min_score=0.65)
        best_rot = max((b[4] for b in rot_hits), default=0.0)
        ok = len(faces) >= 1 and allow_rot and best_rot >= 0.70
        record("Sideways couple selfie (bar 2-person)", ok,
               f"yoloP={len(persons)} uprightFaces={len(faces)} allowRotYuNet={allow_rot} yunet+75={best_rot:.3f}", st)

    # ── 2. Overhead petted tuxedo cat (v2.10.26 + v2.10.27 rotated head lock + body consistency) ───
    p_cat_over = find_photo("media_1798808881582_0747d76f.jpg", search_dirs)
    emb_tux_screen = None
    if p_cat_over:
        st = time.perf_counter()
        im = load_rgb(p_cat_over)
        _, animals = yolo.detect(im)
        cats = [a for a in animals if a[0] == "cat"]
        best_cat = max(cats, key=lambda x: x[5]) if cats else None
        ok = False
        detail = "no cat detected"
        if best_cat:
            w, h = im.size
            crop = im.crop((int(best_cat[1] * w), int(best_cat[2] * h), int(best_cat[3] * w), int(best_cat[4] * h)))
            deg, sc, conf, retried, found = rtmpose.detect_with_canonical_retry(crop)
            emb_tux_screen = opennoodle.embed(crop)
            ok = best_cat[5] >= 0.80 and retried and found and deg in (90, 270) and conf >= 0.58
            detail = f"cat={best_cat[5]:.3f} retried={retried} headDeg={deg} conf={conf:.3f} L={sc['L_eye']:.2f} R={sc['R_eye']:.2f} N={sc['Nose']:.2f}"
        record("Overhead petted tuxedo cat (head retry)", ok, detail, st)

    # ── 3A. Same tuxedo cat original photo consistency (must stay >= 0.90!) ───
    p_cat_orig = find_photo("20260731_122552.jpg", search_dirs)
    if p_cat_orig and emb_tux_screen is not None:
        st = time.perf_counter()
        im = load_rgb(p_cat_orig)
        _, animals = yolo.detect(im)
        best_cat = max([a for a in animals if a[0] == "cat"], key=lambda x: x[5])
        w, h = im.size
        crop = im.crop((int(best_cat[1] * w), int(best_cat[2] * h), int(best_cat[3] * w), int(best_cat[4] * h)))
        emb_tux_orig = opennoodle.embed(crop)
        sim = float(emb_tux_screen @ emb_tux_orig)
        record("Tuxedo cat body Re-ID consistency", sim >= 0.90, f"cat={best_cat[5]:.3f} OpenNoodleSim={sim:.3f} (>=0.90)", st)

    # ── 3A. Overhead petted tuxedo cat (full Android YOLO+EffNet+SigLIP-2 Jury+Carve+180°+Gate) ─
    if p_cat_orig:
        st = time.perf_counter()
        eff_path = assets / "efficientnet_lite2.tflite"
        sig_txt_path = flagship / "siglip2_base_256_text_int8.onnx"
        sig_vis_path = flagship / "siglip2_base_256_vision_int8.onnx"
        sig_tok_path = flagship / "siglip2_tokenizer.model"
        if eff_path.is_file() and sig_txt_path.is_file() and sig_vis_path.is_file() and sig_tok_path.is_file():
            import re, struct, unicodedata

            def _skia_bilinear(arr: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
                sh, sw = arr.shape[:2]
                xs = np.clip((np.arange(dst_w, dtype=np.float32) + 0.5) * (sw / dst_w) - 0.5, 0, sw - 1)
                ys = np.clip((np.arange(dst_h, dtype=np.float32) + 0.5) * (sh / dst_h) - 0.5, 0, sh - 1)
                x0 = np.floor(xs).astype(np.int32); x1 = np.minimum(x0 + 1, sw - 1)
                y0 = np.floor(ys).astype(np.int32); y1 = np.minimum(y0 + 1, sh - 1)
                wx = (xs - x0)[None, :, None]; wy = (ys - y0)[:, None, None]
                f = arr.astype(np.float32)
                out = (f[y0][:, x0] * (1 - wx) + f[y0][:, x1] * wx) * (1 - wy) + \
                      (f[y1][:, x0] * (1 - wx) + f[y1][:, x1] * wx) * wy
                return np.clip(np.round(out), 0, 255).astype(np.uint8)

            def _load_sp(path: Path):
                data = path.read_bytes(); n = len(data); pos = 0
                def rv(end):
                    nonlocal pos; res = 0; sh = 0
                    while pos < end:
                        b = data[pos]; pos += 1; res |= (b & 0x7F) << sh
                        if not (b & 0x80): return res
                        sh += 7
                    return res
                p2id, p2sc, byte_ids, idx = {}, {}, [3] * 256, 0
                while pos < n:
                    tag = rv(n); f = tag >> 3; wt = tag & 7
                    if wt == 2:
                        ln = rv(n); end = pos + ln
                        if f == 1:
                            piece, score, ptype = "", 0.0, 1
                            while pos < end:
                                pt = rv(end); pf = pt >> 3; pw = pt & 7
                                if pf == 1 and pw == 2:
                                    pl = rv(end); piece = data[pos:pos + pl].decode("utf-8", "replace"); pos += pl
                                elif pf == 2 and pw == 5:
                                    score = struct.unpack_from("<f", data, pos)[0]; pos += 4
                                elif pf == 3 and pw == 0: ptype = rv(end)
                                elif pw == 0: rv(end)
                                elif pw == 1: pos += 8
                                elif pw == 2: pos += rv(end)
                                elif pw == 5: pos += 4
                                else: pos = end
                            p2id[piece] = idx; p2sc[piece] = score
                            if ptype == 6 and len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                                byte_ids[int(piece[3:5], 16)] = idx
                            idx += 1
                        pos = end
                    elif wt == 0: rv(n)
                    elif wt == 1: pos += 8
                    elif wt == 5: pos += 4
                    else: break
                return p2id, p2sc, byte_ids

            p2id, p2sc, byte_ids = _load_sp(sig_tok_path)
            def _tok(text: str, max_len: int = 64):
                t = text.strip()
                if not t.endswith("."): t += "."
                cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", t).strip().lower())
                ids = [0] * max_len
                if not cleaned: ids[0] = 1; return ids
                syms = list(cleaned.replace(" ", "\u2581"))
                while len(syms) > 1:
                    bs, bi = -1e30, -1
                    for i in range(len(syms) - 1):
                        sc = p2sc.get(syms[i] + syms[i + 1])
                        if sc is not None and sc > bs: bs, bi = sc, i
                    if bi < 0: break
                    syms[bi] += syms[bi + 1]; syms.pop(bi + 1)
                pos = 0
                for s in syms:
                    if pos >= max_len - 1: break
                    tid = p2id.get(s)
                    if tid is not None: ids[pos] = tid; pos += 1
                    else:
                        for b in s.encode("utf-8"):
                            if pos >= max_len - 1: break
                            ids[pos] = byte_ids[b]; pos += 1
                ids[min(pos, max_len - 1)] = 1
                return ids

            def _u(v): return v / max(1e-8, float(np.linalg.norm(v)))

            txt_s = make_ort_session(sig_txt_path)
            vis_s = make_ort_session(sig_vis_path)
            t_in = txt_s.get_inputs()[0].name; v_in = vis_s.get_inputs()[0].name
            def _enc_txts(prompts):
                ids = np.array([_tok(p) for p in prompts], dtype=np.int64)
                return [_u(v) for v in txt_s.run(["pooler_output"], {t_in: ids})[0].astype(np.float32)]

            def _enc_img_skia(crop_im: Image.Image, roll_deg: float = 0.0):
                arr = np.asarray(crop_im)
                h, w = arr.shape[:2]
                if max(w / h, h / w) > 1.45:
                    s = 256.0 / max(w, h)
                    dw, dh = max(2, int(w * s)), max(2, int(h * s))
                    c = np.full((256, 256, 3), 128, dtype=np.uint8)
                    ox, oy = (256 - dw) // 2, (256 - dh) // 2
                    c[oy:oy + dh, ox:ox + dw] = _skia_bilinear(arr, dw, dh)
                else:
                    c = _skia_bilinear(arr, 256, 256)
                if abs(roll_deg) >= 25.0:
                    c = np.asarray(Image.fromarray(c).rotate(-roll_deg, resample=Image.Resampling.BILINEAR, fillcolor=(128, 128, 128)))
                px = c.astype(np.float32).transpose(2, 0, 1)[None] / 127.5 - 1.0
                return _u(vis_s.run(["pooler_output"], {v_in: px})[0][0].astype(np.float32))

            pet_concepts_spec = [
                (True, ["this is a photo of a domestic pet dog or puppy", "this is a photo of a pet dog"]),
                (True, ["this is a photo of a domestic cat or kitten", "this is a photo of a pet cat or feline"]),
                (True, ["this is a photo of a domestic pet rabbit or bunny with long ears", "this is a photo of a pet bunny rabbit"]),
                (True, ["this is a photo of a domestic pet guinea pig cavy", "this is a photo of a pet guinea pig"]),
                (True, ["this is a photo of a tiny pet hamster, gerbil, or domestic mouse", "this is a photo of a domestic pet hamster"]),
                (True, ["this is a photo of a pet parrot, macaw, cockatoo, lorikeet, cockatiel, budgie, or parakeet", "this is a photo of a tame pet parrot or lovebird indoors or on a hand"]),
                (False, ["this is a photo of a wild outdoor bird in nature, on water, grass, trees, street, or sky", "this is a photo of a pigeon, seagull, sparrow, crow, duck, goose, swan, heron, owl, eagle, or chicken"]),
                (False, ["this is a photo of a pig, piglet, pot-bellied pig, miniature pig, hog, or swine", "this is a photo of a farm pig, sow, wild boar, or warthog"]),
                (False, ["this is a photo of a wild brown bear, grizzly bear, black bear, or polar bear", "this is a photo of a large bear in nature or a zoo"]),
                (False, ["this is a photo of a monkey, macaque, baboon, capuchin, marmoset, or langur", "this is a photo of a lemur or ring-tailed lemur with a black and white striped tail", "this is a photo of a gorilla, chimpanzee, orangutan, gibbon, or sifaka primate", "this is a photo of a monkey, lemur, or primate resting in a zoo enclosure, wire mesh cage, or hammock"]),
                (False, ["this is a photo of cows, cattle, or sheep grazing in a pasture", "this is a photo of a horse, sheep, or goat on a farm", "this is a photo of a mountain goat, ibex, or horned goat on rocks or a hillside"]),
                (False, ["this is a photo of a wild wolf, fox, coyote, hyena, or african wild dog", "this is a photo of a wild raccoon, red panda, meerkat, otter, ferret, coati, skunk, or badger", "this is a photo of a wild squirrel, chipmunk, marmot, prairie dog, capybara, beaver, porcupine, or hedgehog", "this is a photo of a wild tiger, lion, leopard, cheetah, lynx, bobcat, serval, caracal, or cougar", "this is a photo of a zoo mammal such as a deer, elephant, zebra, giraffe, kangaroo, koala, sloth, wombat, or hippo", "this is a photo of a wild animal inside a zoo wire mesh cage, fence enclosure, glass exhibit, or wildlife park"]),
                (False, ["this is a photo of a stuffed plush animal toy, teddy bear, or plush pig, dog, or cat", "this is a photo of a ceramic piggy bank, bronze, stone, wooden, plastic, or painted animal statue figurine", "this is a photo of a person wearing a Halloween wolf mask, animal costume mask, or fursuit head"]),
                (False, ["this is a photo of a human person wearing clothes", "this is a photo of a human man, woman, or child", "this is a photo of bare human feet, legs, ankles, hands, or shoes with no animal"]),
                (False, ["this is a photo of furniture, walls, buildings, or empty room scenery", "this is a photo of backpacks, bags, or household inanimate objects"]),
            ]
            pet_bank = []
            for is_dom, prompts in pet_concepts_spec:
                subs = _enc_txts(prompts)
                pet_bank.append((is_dom, _u(np.mean(subs, axis=0)), subs))

            eff_i = Interpreter(model_path=str(eff_path), num_threads=4); eff_i.allocate_tensors()
            e_in = eff_i.get_input_details()[0]; e_out = eff_i.get_output_details()[0]
            def _run_eff(crop_im: Image.Image):
                arr = np.asarray(crop_im); sh, sw = arr.shape[:2]; sz = 260
                if max(sw / sh, sh / sw) <= 1.15: r = _skia_bilinear(arr, sz, sz)
                else:
                    s = min(sz / sw, sz / sh); dw, dh = max(1, round(sw * s)), max(1, round(sh * s))
                    r = np.full((sz, sz, 3), 128, dtype=np.uint8)
                    r[(sz - dh) // 2:(sz - dh) // 2 + dh, (sz - dw) // 2:(sz - dw) // 2 + dw] = _skia_bilinear(arr, dw, dh)
                eff_i.set_tensor(e_in["index"], r[None]); eff_i.invoke()
                qs, qz = e_out["quantization"]
                return (eff_i.get_tensor(e_out["index"])[0].astype(np.float32) - qz) * qs

            def _score_pet(vec):
                raw = []
                for is_dom, cent, subs in pet_bank:
                    sims = [float(vec @ sv) for sv in subs]
                    if is_dom or len(sims) < 2: raw.append(float(np.mean(sims)))
                    else:
                        mx = max(sims)
                        lse = mx + math.log(sum(math.exp((x - mx) * 28.0) for x in sims) / len(sims)) / 28.0
                        raw.append(0.65 * lse + 0.35 * float(vec @ cent))
                a = np.array(raw, dtype=np.float64); m = max(0.042, float(a.max()))
                ex = np.exp((a - m) * 112.8)
                return ex / (float(ex.sum()) + math.exp((0.042 - m) * 112.8))

            def _verify_overhead_cat_variant(label: str, im_var: Image.Image):
                st_v = time.perf_counter()
                W, H = im_var.size
                canvas, ox, oy, nw, nh = letterbox_rgb(im_var, yolo.in_size, fill=(114, 114, 114))
                yolo.interp.set_tensor(yolo.inp["index"], np.asarray(canvas, dtype=np.uint8)[None])
                yolo.interp.invoke()
                protos = boxes = scores = mcoeffs = None
                for od in yolo.outs:
                    t = yolo.interp.get_tensor(od["index"])
                    qs, qz = od["quantization"]
                    t = (t.astype(np.float32) - qz) * qs
                    if len(t.shape) == 4: protos = t[0]
                    elif t.shape[1] == 4: boxes = t[0].T
                    elif t.shape[1] == 80: scores = t[0].T
                    elif t.shape[1] == 32: mcoeffs = t[0].T
                sxy = 640.0 if np.max(np.abs(boxes[:, :2])) <= 2.0 else 1.0
                def _dec(cid, thr):
                    out = []
                    for i in np.flatnonzero(scores[:, cid] >= thr):
                        cx, cy, bw, bh = boxes[i] * sxy
                        out.append((max(0.0, min(1.0, (cx - bw/2 - ox)/nw)), max(0.0, min(1.0, (cy - bh/2 - oy)/nh)),
                                    max(0.0, min(1.0, (cx + bw/2 - ox)/nw)), max(0.0, min(1.0, (cy + bh/2 - oy)/nh)),
                                    float(scores[i, cid]), mcoeffs[i]))
                    out.sort(key=lambda x: -x[4])
                    kept = []
                    for c in out:
                        if all(box_iou(c, k) < 0.50 for k in kept): kept.append(c)
                    return kept
                pers = _dec(0, 0.25); cats = _dec(15, 0.22)
                if not cats or not pers:
                    record(f"Overhead cat E2E ({label})", False, f"cats={len(cats)} persons={len(pers)}", st_v); return
                cat = cats[0]
                bx1, by1, bx2, by2, cscore, cmc = cat
                bw_p, bh_p = (bx2 - bx1) * W, (by2 - by1) * H
                pad = max(bw_p, bh_p) * 0.14
                x0, y0 = max(0, int(bx1 * W - pad)), max(0, int(by1 * H - pad))
                x1, y1 = min(W, int(bx2 * W + pad)), min(H, int(by2 * H + pad))
                roiL, roiT, roiR, roiB = x0 / W, y0 / H, x1 / W, y1 / H
                tight_im = im_var.crop((x0, y0, x1, y1))
                outW, outH = 256, max(16, int(256 * tight_im.height / max(1, tight_im.width)))
                def _pm(mc, clamp):
                    raw = 1.0 / (1.0 + np.exp(-np.einsum("hwc,c->hw", protos, mc)))
                    xs = roiL + (np.arange(outW) + 0.5) / outW * (roiR - roiL)
                    ys = roiT + (np.arange(outH) + 0.5) / outH * (roiB - roiT)
                    fx = np.clip((ox + xs * nw) / 640.0 * 160.0 - 0.5, 0, 159)
                    fy = np.clip((oy + ys * nh) / 640.0 * 160.0 - 0.5, 0, 159)
                    ix0 = np.floor(fx).astype(int); ix1 = np.minimum(ix0 + 1, 159); wx = fx - ix0
                    iy0 = np.floor(fy).astype(int); iy1 = np.minimum(iy0 + 1, 159); wy = fy - iy0
                    top = raw[np.ix_(iy0, ix0)] + (raw[np.ix_(iy0, ix1)] - raw[np.ix_(iy0, ix0)]) * wx[None, :]
                    bot = raw[np.ix_(iy1, ix0)] + (raw[np.ix_(iy1, ix1)] - raw[np.ix_(iy1, ix0)]) * wx[None, :]
                    bl, bt, br, bb = clamp
                    return (top + (bot - top) * wy[:, None]) * np.outer((ys >= bt) & (ys <= bb), (xs >= bl) & (xs <= br))
                pm_cat = _pm(cmc, (bx1, by1, bx2, by2))
                pm_pers = np.zeros((outH, outW), dtype=np.float32)
                for pr in pers: pm_pers = np.maximum(pm_pers, _pm(pr[5], pr[:4]))
                pet_fg = np.clip((pm_cat - 0.25) / 0.25, 0.0, 1.0)
                cw = np.clip((pm_pers - 0.30) / 0.25, 0.0, 1.0) * (1.0 - pet_fg)
                carved_frac = float(np.mean(cw >= 0.35))
                clean_bg = (pm_cat < 0.30) & (pm_pers < 0.30)
                arr = np.asarray(tight_im.resize((outW, outH), Image.Resampling.BILINEAR), dtype=np.float32)
                bg = np.median(arr[clean_bg], axis=0) if np.sum(clean_bg) > 16 else np.array([128.0, 128.0, 128.0])
                carved_im = Image.fromarray(np.clip(arr * (1 - cw[..., None]) + bg[None, None, :] * cw[..., None], 0, 255).astype(np.uint8))
                eff_carved = _run_eff(carved_im)
                eff_cat = float(eff_carved[281:286].sum()); eff_dog = float(eff_carved[151:269].sum())
                eff_hoof = float(eff_carved[344:356].sum()); eff_ted = float(eff_carved[850])
                p0 = _score_pet(_enc_img_skia(carved_im, 0.0))
                p180 = _score_pet(_enc_img_skia(carved_im, 180.0))
                best_p = p180 if p180[1] >= p0[1] else p0
                dom_p = float(best_p[:6].sum()); cat_p = float(best_p[1]); toy_p = float(best_p[12]); pers_p = float(best_p[13])
                ok = (cscore >= 0.85 and carved_frac >= 0.04 and (eff_cat + eff_dog) >= 0.24 and
                      eff_hoof < 0.03 and eff_ted < 0.06 and dom_p >= 0.80 and cat_p >= 0.60 and toy_p < 0.08 and pers_p < 0.08)
                record(f"Overhead cat E2E ({label})", ok,
                       f"yoloCat={cscore:.3f} carved={carved_frac:.2f} eff(c={eff_cat:.2f},d={eff_dog:.2f}) jury180(dom={dom_p:.3f},cat={cat_p:.3f},toy={toy_p:.3f},pers={pers_p:.3f})", st_v)

            _verify_overhead_cat_variant("1440x1920 scan", load_rgb(p_cat_orig, max_side=1920))
            _verify_overhead_cat_variant("1920x2560 Rescan", load_rgb(p_cat_orig, max_side=2560))
            if p_cat_over:
                im_s = Image.open(p_cat_over).convert("RGB")
                rb = np.asarray(im_s).mean(axis=(1, 2))
                ys = np.where((np.arange(len(rb)) >= 300) & (np.arange(len(rb)) <= 1800) & (rb > 15))[0]
                if len(ys):
                    _verify_overhead_cat_variant("dimmed screenshot band", im_s.crop((0, int(ys[0]), im_s.width, int(ys[-1]) + 1)))

            # ── 3A2. Top-down eating tabby cat & basket tabby cat (dual-confirm + curled-fur mimic guard) ─
            sse_src = (Path(__file__).resolve().parent.parent / "app/src/main/java/com/luminagallery/drive/data/repository/ai/SemanticSearchEngine.kt").read_text(encoding="utf-8")
            m_tag = re.search(r"private val ANIMAL_TAGGER_SPECS[^=]*=\s*listOf\((.*?)\n        \)", sse_src, re.S)
            tag_pairs = re.findall(r'"([^"]+)"\s+to\s+"([^"]+)"', m_tag.group(1)) if m_tag else []
            tag_labels = [x[0] for x in tag_pairs]
            tag_vecs = _enc_txts([x[1] for x in tag_pairs]) if tag_pairs else []
            HOUSEHOLD_TAGS = {"Dog", "Cat", "Rabbit", "Guinea Pig", "Hamster", "Parrot", "Budgie", "Cockatiel"}
            CURLED_MIMICS = {"Sloth", "Hedgehog", "Beaver", "Wombat", "Skunk", "Otter", "Badger", "Squirrel",
                             "Raccoon", "Coati", "Owl", "Koala", "Capybara", "Prairie Dog", "Ferret", "Marten", "Weasel", "Mongoose"}
            CAT_BASE_MIMICS = {"Lynx", "Leopard", "Tiger", "Lion", "Cheetah", "Cougar"}

            def _rival_for(vec):
                bc = bhh = bcd = brv = -1e9; brl = None
                for lbl, tv in zip(tag_labels, tag_vecs):
                    cos = float(vec @ tv)
                    if lbl == "Cat": bc = max(bc, cos)
                    elif lbl in HOUSEHOLD_TAGS:
                        bhh = max(bhh, cos)
                        if lbl == "Dog": bcd = max(bcd, cos)
                    elif cos > brv: brv, brl = cos, lbl
                eff_cl = bhh if bhh >= bc + 0.020 else (bcd if (bc >= 0.072 and bcd >= bc + 0.005) else bc)
                return brl, brv, eff_cl

            def _eval_topdown_cat(label: str, im_td: Image.Image):
                st_td = time.perf_counter()
                W, H = im_td.size
                _, animals = yolo.detect(im_td, animal_thr=0.22)
                cats = [a for a in animals if a[0] == "cat"]
                if not cats:
                    record(f"Top-down tabby E2E ({label})", False, "no YOLO cat", st_td); return
                bc = max(cats, key=lambda x: x[5])
                bx1, by1, bx2, by2, csc = bc[1], bc[2], bc[3], bc[4], bc[5]
                crop = im_td.crop((int(bx1 * W), int(by1 * H), int(bx2 * W), int(by2 * H)))
                ep = _run_eff(crop)
                cat_m = float(ep[281:286].sum()); dog_m = float(ep[151:269].sum())
                big_m = float(ep[286:294].sum()); bear_m = float(ep[294:298].sum())
                hoof_m = float(ep[341:356].sum()); sm_m = float(ep[356:365].sum() + ep[102:107].sum() + ep[298:300].sum() + ep[387])
                rod_m = float(ep[333:339].sum()); prim_m = float(ep[365:385].sum())
                bird_m = float(ep[7:25].sum() + ep[80:101].sum() + ep[127:147].sum())
                animal_m = float(ep[:398].sum())
                runner = max(dog_m, big_m, bear_m, hoof_m, sm_m, rod_m, prim_m, bird_m)
                cat_share = (cat_m / animal_m) if animal_m > 1e-4 else 0.0
                dual = (
                    (csc >= 0.55 and cat_m >= 0.42) or
                    (csc >= 0.80 and cat_m >= 0.25 and cat_m >= runner * 4.0 and sm_m < 0.03 and rod_m < 0.03 and bird_m < 0.03) or
                    (csc >= 0.75 and cat_m >= 0.09 and cat_m >= runner * 4.0 and cat_share >= 0.75 and
                     big_m < 0.03 and sm_m < 0.025 and rod_m < 0.025 and bird_m < 0.025 and bear_m < 0.04 and hoof_m < 0.04 and prim_m < 0.03)
                )
                def _pad(pf):
                    p = max((bx2 - bx1) * W, (by2 - by1) * H) * pf
                    return im_td.crop((max(0, int(bx1 * W - p)), max(0, int(by1 * H - p)), min(W, int(bx2 * W + p)), min(H, int(by2 * H + p))))
                tv = _enc_img_skia(_pad(0.14)); wv = _enc_img_skia(_pad(0.85))
                # Fused 50/50 open-set Pet Jury
                def _raw_pet(vec):
                    raw = []
                    for is_dom, cent, subs in pet_bank:
                        sims = [float(vec @ sv) for sv in subs]
                        if is_dom or len(sims) < 2: raw.append(float(np.mean(sims)))
                        else:
                            mx = max(sims)
                            lse = mx + math.log(sum(math.exp((x - mx) * 28.0) for x in sims) / len(sims)) / 28.0
                            raw.append(0.65 * lse + 0.35 * float(vec @ cent))
                    return np.array(raw, dtype=np.float64)
                fr = 0.5 * _raw_pet(tv) + 0.5 * _raw_pet(wv)
                mx = max(0.042, float(fr.max())); ex = np.exp((fr - mx) * 112.8)
                fp = ex / (float(ex.sum()) + math.exp((0.042 - mx) * 112.8))
                dom_p = float(fp[:6].sum()); cat_p = float(fp[1]); wild_p = float(fp[11])
                tl, tc, tcl = _rival_for(tv); wl, wc, wcl = _rival_for(wv)
                curled = CURLED_MIMICS if dual else set()
                mimics = CAT_BASE_MIMICS | curled
                tm = tl in mimics; wm = wl in mimics
                vetoed = None
                if not tm and tc >= 0.088 and tc >= tcl + 0.004: vetoed = f"wild-rival-{tl}"
                elif not wm and wc >= 0.088 and wc >= wcl + 0.008 and (tcl - tc) < 0.024: vetoed = f"wild-rival-wide-{wl}"
                else:
                    ad = ((tc - tcl) + (wc - wcl)) * 0.5
                    if (not tm) and (not wm) and tc >= 0.088 and wc >= 0.088 and ad >= 0.002: vetoed = f"wild-rival-{tl}"
                    elif (tm ^ wm):
                        nm_c, nm_cl, nm_l = (tc, tcl, tl) if not tm else (wc, wcl, wl)
                        if nm_c >= 0.088 and nm_c >= nm_cl + 0.004 and ad >= 0.004: vetoed = f"wild-rival-{nm_l}"
                    elif tm and wm and tc > tcl and wc > wcl:
                        if (tl in curled or wl in curled):
                            if ((max(tc, wc) >= 0.108 and min(tc, wc) >= 0.098 and ad >= 0.022) or (max(tc, wc) >= 0.118 and ad >= 0.020)):
                                vetoed = f"wild-rival-{tl}"
                        elif max(tc, wc) >= 0.098 and ad >= 0.015:
                            vetoed = f"wild-rival-{tl}"
                ok = dual and vetoed is None and dom_p >= 0.45 and cat_p >= 0.08 and wild_p < 0.05
                record(f"Top-down tabby E2E ({label})", ok,
                       f"yolo={csc:.3f} effCat={cat_m:.3f} dual={dual} dom={dom_p:.3f} cat={cat_p:.3f} T={tl}:{tc:.3f} W={wl}:{wc:.3f} veto={vetoed}", st_td)

            p_eat_scr = find_photo("media_1798822142469_b72b962a.jpg", search_dirs)
            if p_eat_scr:
                im_es = Image.open(p_eat_scr).convert("RGB")
                rb = np.asarray(im_es).mean(axis=(1, 2))
                ys = np.where((np.arange(len(rb)) >= 300) & (np.arange(len(rb)) <= 1800) & (rb > 15))[0]
                if len(ys):
                    eband = im_es.crop((0, int(ys[0]), im_es.width, int(ys[-1]) + 1))
                    eunscr = Image.fromarray(np.clip(np.asarray(eband, dtype=np.float32) / 0.75, 0, 255).astype(np.uint8))
                    _eval_topdown_cat("eating cat @1920", eunscr.resize((1440, 1920), Image.Resampling.BILINEAR))
                    _eval_topdown_cat("eating cat @2560 Rescan", eunscr.resize((1920, 2560), Image.Resampling.BILINEAR))
                    _eval_topdown_cat("eating cat dimmed band", eband)
            p_basket = find_photo("20260508_182221.jpg", search_dirs)
            if p_basket:
                _eval_topdown_cat("basket cat #1 @1920", load_rgb(p_basket, max_side=1920))
                _eval_topdown_cat("basket cat #1 @2560 Rescan", load_rgb(p_basket, max_side=2560))
            p_basket2 = find_photo("20260508_182217.jpg", search_dirs)
            if p_basket2:
                _eval_topdown_cat("basket cat #2 @1920", load_rgb(p_basket2, max_side=1920))
                _eval_topdown_cat("basket cat #2 @2560 Rescan", load_rgb(p_basket2, max_side=2560))
            p_greybed = find_photo("20250926_101835.jpg", search_dirs)
            if p_greybed:
                _eval_topdown_cat("grey-bed cat @1920", load_rgb(p_greybed, max_side=1920))
                _eval_topdown_cat("grey-bed cat @2560 Rescan", load_rgb(p_greybed, max_side=2560))
            p_bed = find_photo("20260509_133911.jpg", search_dirs)
            if p_bed:
                _eval_topdown_cat("bed cat @1920", load_rgb(p_bed, max_side=1920))

    # ── 3B. Upright cat 0-deg zero-retry fast path ────────────────────────────
    p_cat_up = find_photo("20251008_213723.jpg", search_dirs)
    if p_cat_up:
        st = time.perf_counter()
        im = load_rgb(p_cat_up)
        _, animals = yolo.detect(im)
        best_cat = max([a for a in animals if a[0] == "cat"], key=lambda x: x[5])
        w, h = im.size
        crop = im.crop((int(best_cat[1] * w), int(best_cat[2] * h), int(best_cat[3] * w), int(best_cat[4] * h)))
        deg, sc, conf, retried, found = rtmpose.detect_with_canonical_retry(crop)
        ok = best_cat[5] >= 0.80 and (not retried) and found and deg == 0 and conf >= 0.80
        record("Upright cat (0-deg zero-retry fast path)", ok, f"cat={best_cat[5]:.3f} retried={retried} deg={deg} conf={conf:.3f}", st)

    # ── 3C. Curled-up back-of-head cat negative control (0 false head locks!) ─
    p_cat_back = find_photo("7fac20d7-07b3-40ac-a28f-858dee88db9c.jpg", search_dirs)
    if p_cat_back:
        st = time.perf_counter()
        im = load_rgb(p_cat_back)
        _, animals = yolo.detect(im)
        best_cat = max([a for a in animals if a[0] == "cat"], key=lambda x: x[5])
        w, h = im.size
        crop = im.crop((int(best_cat[1] * w), int(best_cat[2] * h), int(best_cat[3] * w), int(best_cat[4] * h)))
        deg, sc, conf, retried, found = rtmpose.detect_with_canonical_retry(crop)
        ok = best_cat[5] >= 0.80 and retried and (not found)
        record("Curled back-of-head cat (no fake head)", ok, f"cat={best_cat[5]:.3f} retried={retried} foundHead={found}", st)

    # ── 3D. Longitudinal tabby cat across 8 months (body Re-ID >= 0.60) ───────
    p_tab1 = find_photo("20250926_101835.jpg", search_dirs)
    p_tab2 = find_photo("20260508_182217.jpg", search_dirs)
    if p_tab1 and p_tab2:
        st = time.perf_counter()
        vecs = []
        for pt in (p_tab1, p_tab2):
            im = load_rgb(pt)
            _, animals = yolo.detect(im)
            bc = max([a for a in animals if a[0] == "cat"], key=lambda x: x[5])
            w, h = im.size
            vecs.append(opennoodle.embed(im.crop((int(bc[1] * w), int(bc[2] * h), int(bc[3] * w), int(bc[4] * h)))))
        sim = float(vecs[0] @ vecs[1])
        record("Tabby cat longitudinal 8-mo Re-ID", sim >= 0.60, f"OpenNoodleSim={sim:.3f} (>=0.60)", st)

    # ── 4. Painting scene (Sara + blond boy, both subjects) ───────────────────
    for fn, min_p, min_f in (("IMG_20261211_122448.jpg", 2, 2), ("IMG_20261211_122455.jpg", 2, 1)):
        p = find_photo(fn, search_dirs)
        if p:
            st = time.perf_counter()
            im = load_rgb(p)
            persons, _ = yolo.detect(im)
            faces = scrfd.detect(im, score_thr=0.45)
            # Verify ScanPipelineOptimizer NEVER disables deep rescue on a 2-person painting photo!
            all_tiles_allowed = all(
                scan_pipeline_should_run_deep_head_tile(len(persons), b[2] - b[0], b[3] - b[1], (b[2] - b[0]) * (b[3] - b[1]))
                for b in persons
            )
            ok = len(persons) >= min_p and len(faces) >= min_f and all_tiles_allowed
            record(f"Painting subjects ({fn})", ok,
                   f"yoloP={len(persons)} scrfdFaces={len(faces)} deepTilesAllowed={all_tiles_allowed}", st)

    # ── 5. Sinterklaas foreground portraits ───────────────────────────────────
    for fn in ("20221126_100932.jpg", "20221126_101056.jpg", "20221126_101220.jpg"):
        p = find_photo(fn, search_dirs)
        if p:
            st = time.perf_counter()
            im = load_rgb(p)
            persons, _ = yolo.detect(im)
            faces = scrfd.detect(im, score_thr=0.45)
            ok = len(persons) >= 1 and len(faces) >= 1
            record(f"Sinterklaas portrait ({fn})", ok,
                   f"yoloP={len(persons)} scrfdFaces={len(faces)} topScrfd={max((f[4] for f in faces), default=0.0):.3f}", st)

    # ── 6. Crowd & Lego Car bystander speedup + foreground preservation ───────
    total_crowd_tiles = 0
    total_skipped_deep = 0
    total_skipped_rot = 0
    for fn in ("IMG_20181022_102214.jpg", "20221126_100922.jpg", "20221126_101024.jpg", "20221126_101038.jpg"):
        p = find_photo(fn, search_dirs)
        if p:
            st = time.perf_counter()
            im = load_rgb(p)
            w, h = im.size
            persons, _ = yolo.detect(im)
            faces = scrfd.detect(im, score_thr=0.50)
            skipped_deep = 0
            skipped_rot = 0
            fg_tile_skipped = False
            for pb in persons:
                # Approximate head tile = top 45% of person box
                tw = pb[2] - pb[0]
                th = (pb[3] - pb[1]) * 0.45
                tarea = tw * th
                min_px = int(min(tw * w, th * h))
                total_crowd_tiles += 1
                allow_d = scan_pipeline_should_run_deep_head_tile(len(persons), tw, th, tarea)
                allow_r = scan_pipeline_should_run_extreme_yunet(len(persons), tarea, min_px)
                if not allow_d:
                    skipped_deep += 1
                    total_skipped_deep += 1
                    if tw >= 0.22 or (pb[3] - pb[1]) >= 0.50:
                        fg_tile_skipped = True
                if not allow_r:
                    skipped_rot += 1
                    total_skipped_rot += 1
            ok = len(persons) >= 6 and (not fg_tile_skipped) and (skipped_deep >= 1 or skipped_rot >= 1)
            record(f"Crowd tile savings ({fn})", ok,
                   f"yoloP={len(persons)} scrfd={len(faces)} skippedDeep={skipped_deep}/{len(persons)} skippedRotYuNet={skipped_rot}/{len(persons)}", st)

    # ── 7. Back-of-head negative controls (v2.10.24 regression check) ─────────
    for fn in ("20250428_155241.jpg", "20241025_112250.jpg"):
        p = find_photo(fn, search_dirs)
        if p:
            st = time.perf_counter()
            im = load_rgb(p)
            faces_strict = scrfd.detect(im, score_thr=0.60)
            ok = len(faces_strict) <= 1
            record(f"Back-of-head control ({fn})", ok,
                   f"scrfd>=0.60={len(faces_strict)} top={max((f[4] for f in faces_strict), default=0.0):.3f}", st)

    # ── 8. Clean solo portraits -> eager Depth deferral check ─────────────────
    solo_deferred = 0
    for fn in ("20210510_205002.jpg", "20210510_205011.jpg", "20250826_154414.jpg"):
        p = find_photo(fn, search_dirs)
        if p:
            st = time.perf_counter()
            im = load_rgb(p)
            persons, _ = yolo.detect(im)
            faces = scrfd.detect(im, score_thr=0.50, size=640)
            if not faces:
                faces = scrfd.detect(im, score_thr=0.50, size=320)
            min_w = min((f[2] - f[0] for f in faces), default=0.0)
            top_c = max((f[4] for f in faces), default=0.0)
            can_defer = scan_pipeline_can_defer_solo_depth(len(faces), len(persons), min_w, top_c)
            if can_defer:
                solo_deferred += 1
            ok = len(persons) == 1 and len(faces) == 1 and top_c >= 0.72
            record(f"Solo portrait ({fn})", ok,
                   f"yoloP={len(persons)} scrfd={len(faces)} relW={min_w:.3f} conf={top_c:.3f} deferDepth={can_defer}", st)

    # ── 9. Mirror / Rollercoaster / Multi-person recall check (SCRFD 640+320 + YuNet) ─
    for fn, min_f in (("20251127_165939.jpg", 2), ("20251224_151541.jpg", 2)):
        p = find_photo(fn, search_dirs)
        if p:
            st = time.perf_counter()
            im = load_rgb(p)
            persons, _ = yolo.detect(im)
            faces = scrfd.detect(im, score_thr=0.45, size=640)
            if len(faces) < min_f:
                y_hits = yunet.detect(im, min_score=0.55)
                for yh in y_hits:
                    if all(box_iou(yh, f) < 0.35 for f in faces):
                        faces.append(yh)
            ok = len(faces) >= min_f
            record(f"Multi/Mirror recall ({fn})", ok,
                   f"yoloP={len(persons)} combinedFaces={len(faces)} minExpected={min_f}", st)

    # ── 10. v2.10.32 E2E: Sideways couple selfie (EXACT tile + YuNet + shared YOLO + upright SigLIP-2 + AdaFace)
    #         + Tap-anywhere-to-scan-missed 11 non-face negative controls ─────────
    p_couple_e2e = find_photo("media_1798805609740_d2e7cd00.jpg", search_dirs)
    sig_txt_p = flagship / "siglip2_base_256_text_int8.onnx"
    sig_vis_p = flagship / "siglip2_base_256_vision_int8.onnx"
    sig_tok_p = flagship / "siglip2_tokenizer.model"
    ada_p = flagship / "adaface_ir_101_fp16.onnx"
    if p_couple_e2e and sig_txt_p.is_file() and sig_vis_p.is_file() and sig_tok_p.is_file() and ada_p.is_file():
        import re, struct, unicodedata

        def _load_sp_10(path: Path):
            data = path.read_bytes(); n = len(data); pos = 0
            def rv(end):
                nonlocal pos; res = 0; sh = 0
                while pos < end:
                    b = data[pos]; pos += 1; res |= (b & 0x7F) << sh
                    if not (b & 0x80): return res
                    sh += 7
                return res
            p2id, p2sc, byte_ids, idx = {}, {}, [3] * 256, 0
            while pos < n:
                tag = rv(n); f = tag >> 3; wt = tag & 7
                if wt == 2:
                    ln = rv(n); end = pos + ln
                    if f == 1:
                        piece, score, ptype = "", 0.0, 1
                        while pos < end:
                            pt = rv(end); pf = pt >> 3; pw = pt & 7
                            if pf == 1 and pw == 2:
                                pl = rv(end); piece = data[pos:pos + pl].decode("utf-8", "replace"); pos += pl
                            elif pf == 2 and pw == 5:
                                score = struct.unpack_from("<f", data, pos)[0]; pos += 4
                            elif pf == 3 and pw == 0: ptype = rv(end)
                            elif pw == 0: rv(end)
                            elif pw == 1: pos += 8
                            elif pw == 2: pos += rv(end)
                            elif pw == 5: pos += 4
                            else: pos = end
                        p2id[piece] = idx; p2sc[piece] = score
                        if ptype == 6 and len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                            byte_ids[int(piece[3:5], 16)] = idx
                        idx += 1
                    pos = end
                elif wt == 0: rv(n)
                elif wt == 1: pos += 8
                elif wt == 5: pos += 4
                else: break
            return p2id, p2sc, byte_ids

        _p2id, _p2sc, _byte_ids = _load_sp_10(sig_tok_p)
        _txt_s = make_ort_session(sig_txt_p)
        _vis_s = make_ort_session(sig_vis_p)
        _tin = _txt_s.get_inputs()[0].name; _vin = _vis_s.get_inputs()[0].name

        def _u10(v): return v / max(1e-8, float(np.linalg.norm(v)))
        def _tok10(text: str):
            t = text.strip()
            if not t.endswith("."): t += "."
            cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", t).strip().lower())
            ids = [0] * 64; syms = list(cleaned.replace(" ", "\u2581"))
            while len(syms) > 1:
                bs, bi = -1e30, -1
                for i in range(len(syms) - 1):
                    sc = _p2sc.get(syms[i] + syms[i + 1])
                    if sc is not None and sc > bs: bs, bi = sc, i
                if bi < 0: break
                syms[bi] += syms[bi + 1]; syms.pop(bi + 1)
            pos = 0
            for s in syms:
                if pos >= 63: break
                tid = _p2id.get(s)
                if tid is not None: ids[pos] = tid; pos += 1
                else:
                    for b in s.encode("utf-8"):
                        if pos >= 63: break
                        ids[pos] = _byte_ids[b]; pos += 1
            ids[min(pos, 63)] = 1
            return ids

        def _et10(prompts):
            ids = np.array([_tok10(x) for x in prompts], dtype=np.int64)
            return [_u10(v) for v in _txt_s.run(["pooler_output"], {_tin: ids})[0].astype(np.float32)]

        def _lse10(vec, subs, g=28.0):
            cs = [float(vec @ s) for s in subs]; m = max(cs)
            return m + math.log(sum(math.exp((c - m) * g) for c in cs) / len(cs)) / g

        def _enc10(im_src: Image.Image, box, pad_m=1.15, roll_pil=0.0):
            w, h = im_src.size
            cx = (box[0] + box[2]) * 0.5 * w; cy = (box[1] + box[3]) * 0.5 * h
            half = max((box[2] - box[0]) * w, (box[3] - box[1]) * h) * 0.5 * pad_m
            if abs(roll_pil) >= 25.0:
                hr = half * 1.45
                patch = im_src.crop((max(0, int(cx - hr)), max(0, int(cy - hr)), min(w, int(cx + hr)), min(h, int(cy + hr))))
                patch = patch.rotate(roll_pil, resample=Image.Resampling.BILINEAR, expand=False)
                pw, ph = patch.size; ch = max(8, int(min(pw, ph) / 1.45))
                crop = patch.crop(((pw - ch) // 2, (ph - ch) // 2, (pw + ch) // 2, (ph + ch) // 2))
            else:
                crop = im_src.crop((max(0, int(cx - half)), max(0, int(cy - half)), min(w, int(cx + half)), min(h, int(cy + half))))
            sq = crop.resize((256, 256), Image.Resampling.BILINEAR)
            blob = np.ascontiguousarray(((np.asarray(sq, dtype=np.float32) / 127.5) - 1.0).transpose(2, 0, 1)[None], dtype=np.float32)
            return _u10(_vis_s.run(["pooler_output"], {_vin: blob})[0][0].astype(np.float32))

        _fj_specs = [
            ["this is a photo of a real living human person", "this is a photo of a candid portrait of a real person", "this is a photo of a real living man, woman, or child"],
            ["this is a photo of a painted illustration or fantasy book cover artwork", "this is a photo of a comic book drawing or oil painting portrait"],
            ["this is a photo of a retail storefront window display poster of a model", "this is a photo of a printed advertisement poster or billboard inside a shop window", "this is a photo of a framed poster, magazine cover, or advertisement display on a wall"],
            ["this is a photo of a television screen displaying a broadcast", "this is a photo of a smartphone screenshot of instagram, twitter, youtube, or a social media meme post", "this is a photo of a computer monitor, laptop screen, or tablet screen displaying a photo"],
            ["this is a photo of a bronze bust, stone statue, or marble sculpture", "this is a photo of a carved museum monument sculpture"],
            ["this is a photo of a plastic doll or porcelain toy figurine", "this is a photo of a retail store mannequin or wax museum figure"],
            ["this is a photo of a monkey, ape, chimpanzee, or langur primate", "this is a photo of a wild monkey in a zoo"],
            ["this is a photo of a pig, cow, dog, cat, bear, or animal snout", "this is a photo of a farm animal or wild animal head"],
            ["this is a photo of a cartoon character or anime drawing", "this is a photo of a 3d animated fictional caricature"],
        ]
        _fj_subs = [_et10(ps) for ps in _fj_specs]
        _nfo_subs = _et10([
            "this is a photo of clothing fabric, a jacket hood, folds of cloth, or inanimate background with no human face",
            "this is a photo of a finger, hand, ear, object, or blurry texture with no eyes or face",
        ])
        _rf_vec = _u10(np.mean(_et10([
            "a photo of a real human face looking toward the camera with visible eyes, nose, and mouth",
            "a photo of a person's real face",
        ]), axis=0))
        _boh_vec = _u10(np.mean(_et10([
            "a photo of the back of a person's head covered in hair with no face visible",
            "a photo of human hair from behind with no eyes, nose, or mouth",
        ]), axis=0))

        def _eval_face_jury10(im_src, box, roll_pil=0.0):
            tv = _enc10(im_src, box, 1.15, roll_pil); wv = _enc10(im_src, box, 1.85, roll_pil)
            ts = [_lse10(tv, subs) for subs in _fj_subs]; ws = [_lse10(wv, subs) for subs in _fj_subs]
            fused = [0.5 * a + 0.5 * b for a, b in zip(ts, ws)]
            mx = max([0.042] + fused); exps = [math.exp((s - mx) * 100.0) for s in fused]
            probs = [e / (math.exp((0.042 - mx) * 100.0) + sum(exps)) for e in exps]
            nfo = _lse10(tv, _nfo_subs, 28.0)
            rf = float(tv @ _rf_vec); boh = float(tv @ _boh_vec)
            return probs[0], ts[0], nfo, (boh >= 0.078 and (boh - rf) >= 0.004)

        # 10A. Full Android E2E on cropped bar couple photo (no black bars)
        st = time.perf_counter()
        raw_c = ImageOps.exif_transpose(Image.open(p_couple_e2e)).convert("RGB")
        arr_c = np.asarray(raw_c); nz_c = np.flatnonzero(arr_c.mean(axis=(1, 2)) > 6.0)
        im_c = raw_c.crop((0, int(nz_c[0]), raw_c.width, int(nz_c[-1]) + 1)) if nz_c.size else raw_c
        cw, ch = im_c.size
        c_persons, _ = yolo.detect(im_c)
        c_faces = scrfd.detect(im_c, score_thr=0.50)
        pb = c_persons[0][:4]; pw = pb[2] - pb[0]; ph = pb[3] - pb[1]
        ht = max(0.0, pb[1] - ph * 0.08); hb = min(1.0, min(pb[3] + ph * 0.06, pb[1] + max(ph * 0.46, min(pw * 0.92, ph * 0.54))))
        hl = max(0.0, min(1.0, pb[0] + pw * 0.38)); hr = min(1.0, pb[2] + pw * 0.14)
        tile_exact = im_c.crop((int(hl * cw), int(ht * ch), int(hr * cw), int(hb * ch)))
        yn_hits = yunet.detect(tile_exact.rotate(-75, expand=True), min_score=0.66)
        yn_best = max((b[4] for b in yn_hits), default=0.0)
        guy2_norm = (0.373, 0.386, 0.797, 0.613)
        # Shared merged couple body check (mirrors SemanticSegmentationEngine.findSharedMergedCouplePersonForFace)
        shared_yolo_ok = (len(c_persons) == 1 and c_persons[0][4] >= 0.45 and pw >= 0.50 and ph >= 0.35
                          and (guy2_norm[2] - guy2_norm[0]) >= 0.11 and (ph / (guy2_norm[3] - guy2_norm[1])) <= 6.5
                          and box_iou(c_faces[0][:4], guy2_norm) < 0.25)
        g2_real, g2_treal, g2_nfo, g2_boh = _eval_face_jury10(im_c, guy2_norm, roll_pil=-69.5)
        ok_c = yn_best >= 0.75 and shared_yolo_ok and g2_real >= 0.75 and (g2_nfo < g2_treal) and (not g2_boh)
        record("Couple selfie E2E (tile+YuNet+sharedYOLO+Jury)", ok_c,
               f"yn+75={yn_best:.3f} sharedYolo={shared_yolo_ok} realP={g2_real:.3f} nfo-r={g2_nfo-g2_treal:+.4f} boh={g2_boh}", st)

        # 10B. Tap-anywhere-to-scan-missed: 11 non-face negative controls MUST ALL be rejected!
        st = time.perf_counter()
        neg_taps = [
            ("speaker", im_c, (0.78, 0.25), 0.14),
            ("ceiling", im_c, (0.35, 0.10), 0.14),
            ("hair_crown", im_c, (0.20, 0.19), 0.14),
            ("shirt_chest", im_c, (0.58, 0.74), 0.16),
            ("beer_glass", im_c, (0.22, 0.68), 0.16),
            ("dark_jacket", im_c, (0.88, 0.56), 0.14),
            ("shoulder_gap", im_c, (0.48, 0.62), 0.14),
        ]
        p_boh_t = find_photo("20250428_155241.jpg", search_dirs)
        if p_boh_t:
            im_bt = load_rgb(p_boh_t)
            neg_taps.append(("back_of_head", im_bt, (0.47, 0.36), 0.14))
            neg_taps.append(("jacket_torso", im_bt, (0.47, 0.60), 0.14))
        p_st_t = find_photo("20251219_214850.jpg", search_dirs)
        if p_st_t:
            im_st = load_rgb(p_st_t)
            neg_taps.append(("purple_wall", im_st, (0.20, 0.25), 0.14))
            neg_taps.append(("dark_audience", im_st, (0.30, 0.75), 0.14))
        false_accepts = []
        for nm, im_n, (tx, ty), side in neg_taps:
            nw_i, nh_i = im_n.size
            hw_n = side * 0.5; hh_n = side * 0.5 * (nw_i / nh_i)
            bx = (max(0.0, tx - hw_n), max(0.0, ty - hh_n), min(1.0, tx + hw_n), min(1.0, ty + hh_n))
            rp, tr, nfo, boh = _eval_face_jury10(im_n, bx, roll_pil=0.0)
            # Stage 7 gate: must have !boh, rp >= 0.60, tr >= 0.088, nfo <= tr - 0.004
            stage7_jury_ok = (not boh) and (rp >= 0.60) and (tr >= 0.088) and (nfo <= tr - 0.004)
            roi_n = im_n.crop((max(0, int((tx - 0.12) * nw_i)), max(0, int((ty - 0.12) * nh_i)),
                               min(nw_i, int((tx + 0.12) * nw_i)), min(nh_i, int((ty + 0.12) * nh_i))))
            s16_hits = scrfd.detect(roi_n, score_thr=0.16)
            if stage7_jury_ok or len(s16_hits) > 0:
                false_accepts.append(f"{nm}(rp={rp:.2f},boh={boh},n-r={nfo-tr:+.3f},s16={len(s16_hits)})")
        record("Tap-to-scan non-face negative controls", len(false_accepts) == 0,
               f"rejected={len(neg_taps)-len(false_accepts)}/{len(neg_taps)} falseAccepts={false_accepts}", st)

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    print("\n" + "=" * 96)
    print(f"REAL-PHOTO BENCHMARK SUMMARY: {passed}/{len(results)} PASSED, {failed} FAILED")
    print(f"  Crowd tiles analyzed: {total_crowd_tiles} | Deep rescues skipped: {total_skipped_deep} | Extreme rot-YuNet skipped: {total_skipped_rot}")
    print(f"  Clean solo portraits deferring eager Depth Anything V2: {solo_deferred}/3")
    print("=" * 96)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
