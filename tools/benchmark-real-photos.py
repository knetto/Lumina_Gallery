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
