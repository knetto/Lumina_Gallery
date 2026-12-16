"""Generate and benchmark FP16 and Static Calibrated INT8 variants of glintr100.onnx
against the FP32 baseline on:
  1. Official 6,000 LFW verification pairs (Accuracy, ROC-AUC, TAR@0%/0.1%/1% FAR)
  2. Low-resolution 16x16 crop degradation test
  3. Cross-model embedding compatibility cos(FP32, Quant)
  4. Pre-L2 raw feature norm ||z|| distribution (crucial for FIQA gates!)
  5. File size and 4-thread CPU latency (arena=False and arena=True)

Calibration uses 250 real LFW faces strictly DISJOINT from lfw_pairs.txt.
"""
import io
import os
import random
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnx import version_converter
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

sys.path.insert(0, str(Path("build/eval").resolve()))
from bench_face_detectors import ScrfdDetector  # noqa: E402
from bench_lfw_identity import align_face, load_pairs  # noqa: E402


FP32_PATH = Path("build/eval/models/glintr100.onnx")
PREPROC_PATH = Path("build/eval/models/glintr100_preproc.onnx")
FP16_PATH = Path("build/eval/models/glintr100_fp16.onnx")
INT8_PATH = Path("build/eval/models/glintr100_int8.onnx")
DET_PATH = Path("app/src/main/flagship_assets/face_detection_scrfd_10g.onnx")
CACHE_PATH = Path("build/eval/cache/lfw_aligned_112.npz")


def make_session(path: Path, threads: int = 4, arena: bool = False) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    opts.enable_cpu_mem_arena = arena
    opts.enable_mem_pattern = arena
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def crops_to_nchw_pair(crops_uint8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = crops_uint8.astype(np.float32)
    a1 = np.ascontiguousarray(((arr - 127.5) / 127.5).transpose(0, 3, 1, 2), dtype=np.float32)
    a2 = np.ascontiguousarray(((arr[:, :, ::-1, :] - 127.5) / 127.5).transpose(0, 3, 1, 2), dtype=np.float32)
    return a1, a2


def run_glint_batch(
    sess: ort.InferenceSession,
    keys: list[str],
    crops_uint8: np.ndarray,
    batch_size: int = 32,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    effective_bs = 1 if (in_shape and in_shape[0] == 1) else batch_size

    vecs: dict[str, np.ndarray] = {}
    norms: dict[str, float] = {}
    n = len(keys)
    t0 = time.perf_counter()
    for start in range(0, n, effective_bs):
        end = min(n, start + effective_bs)
        a1, a2 = crops_to_nchw_pair(crops_uint8[start:end])
        try:
            r1 = sess.run([out_name], {in_name: a1})[0]
            r2 = sess.run([out_name], {in_name: a2})[0]
        except Exception:
            r1 = np.stack([sess.run([out_name], {in_name: a1[k:k+1]})[0][0] for k in range(len(a1))], axis=0)
            r2 = np.stack([sess.run([out_name], {in_name: a2[k:k+1]})[0][0] for k in range(len(a2))], axis=0)
        n1 = np.linalg.norm(r1, axis=1, keepdims=True)
        n2 = np.linalg.norm(r2, axis=1, keepdims=True)
        v = (r1 / np.maximum(1e-8, n1)) + (r2 / np.maximum(1e-8, n2))
        nv = np.linalg.norm(v, axis=1, keepdims=True)
        v = (v / np.maximum(1e-8, nv)).astype(np.float32)
        for j, key in enumerate(keys[start:end]):
            vecs[key] = v[j]
            norms[key] = float(n1[j, 0])
        if end % 2000 == 0 or end == n:
            print(f"    evaluated {end}/{n} ({time.perf_counter() - t0:.1f}s)...", flush=True)
    return vecs, norms


class FaceCalibReader(CalibrationDataReader):
    def __init__(self, in_name: str, tensors: list[np.ndarray]):
        self.in_name = in_name
        self.iter = iter(tensors)

    def get_next(self):
        t = next(self.iter, None)
        return None if t is None else {self.in_name: t}


def build_variants(calib_tensors: list[np.ndarray]):
    model = onnx.load(str(FP32_PATH))
    in_name = model.graph.input[0].name
    print(f"FP32 graph nodes={len(model.graph.node)}, in={in_name}", flush=True)

    if not FP16_PATH.is_file():
        print(f"==> Building FP16: {FP16_PATH}", flush=True)
        m_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save_model(m_fp16, str(FP16_PATH), save_as_external_data=False)

    if not INT8_PATH.is_file():
        if not PREPROC_PATH.is_file():
            op13_path = PREPROC_PATH.with_name("glintr100_op13.onnx")
            if not op13_path.is_file():
                m13 = version_converter.convert_version(model, 13)
                m13.ir_version = max(m13.ir_version, 7)
                onnx.save_model(m13, str(op13_path), save_as_external_data=False)
            print(f"==> Preprocessing opset-13 FP32 (Conv+BN fusion & shape opt): {PREPROC_PATH}", flush=True)
            try:
                quant_pre_process(
                    str(op13_path),
                    str(PREPROC_PATH),
                    skip_optimization=False,
                    skip_onnx_shape=False,
                    skip_symbolic_shape=False,
                    auto_merge=True,
                )
            except Exception as exc:
                print(f"    symbolic shape fallback due to: {exc}", flush=True)
                quant_pre_process(
                    str(op13_path),
                    str(PREPROC_PATH),
                    skip_optimization=False,
                    skip_onnx_shape=False,
                    skip_symbolic_shape=True,
                    auto_merge=True,
                )
        pre_model = onnx.load(str(PREPROC_PATH))
        pre_in_name = pre_model.graph.input[0].name
        tail_nodes = []
        for n in reversed(pre_model.graph.node):
            if n.op_type in ("Gemm", "BatchNormalization", "Flatten", "MatMul"):
                if n.name:
                    tail_nodes.append(n.name)
                if n.op_type in ("Gemm", "MatMul"):
                    break
            else:
                break
        tail_nodes.reverse()
        print(
            f"==> Building Static QDQ INT8: {INT8_PATH} (250 disjoint LFW faces, pre_nodes={len(pre_model.graph.node)}, excluding tail={tail_nodes})...",
            flush=True,
        )
        quantize_static(
            model_input=str(PREPROC_PATH),
            model_output=str(INT8_PATH),
            calibration_data_reader=FaceCalibReader(pre_in_name, calib_tensors),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=tail_nodes,
            per_channel=True,
        )


def bench_latency(path: Path, arena: bool) -> float:
    sess = make_session(path, threads=4, arena=arena)
    in_name = sess.get_inputs()[0].name
    x = np.random.RandomState(7).randn(1, 3, 112, 112).astype(np.float32)
    for _ in range(3):
        sess.run(None, {in_name: x})
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        sess.run(None, {in_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def eval_lfw(pairs, vecs: dict[str, np.ndarray]):
    pos, neg = [], []
    for a, b, is_same in pairs:
        if a not in vecs or b not in vecs:
            continue
        s = float(np.dot(vecs[a], vecs[b]))
        (pos if is_same else neg).append(s)
    pos = np.array(pos, dtype=np.float32)
    neg = np.array(neg, dtype=np.float32)
    all_s = np.concatenate([pos, neg])
    all_y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1)
    auc = (ranks[all_y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    best_acc, best_th = 0.0, 0.0
    for th in np.linspace(0.05, 0.70, 261):
        acc = (np.sum(pos >= th) + np.sum(neg < th)) / (len(pos) + len(neg))
        if acc > best_acc:
            best_acc, best_th = float(acc), float(th)
    tar0 = float(np.mean(pos > float(np.max(neg))))
    tar01 = float(np.mean(pos >= float(np.quantile(neg, 0.999))))
    tar1 = float(np.mean(pos >= float(np.quantile(neg, 0.99))))
    return {
        "pairs": len(all_s),
        "acc": best_acc,
        "th": best_th,
        "auc": float(auc),
        "tar0": tar0,
        "tar01": tar01,
        "tar1": tar1,
        "pos_mean": float(pos.mean()),
        "neg_p99": float(np.quantile(neg, 0.99)),
    }


def main():
    pairs = load_pairs("build/eval/datasets/lfw_pairs.txt")
    needed = {p for a, b, _ in pairs for p in (a, b)}
    print(f"LFW pairs={len(pairs)}, unique needed={len(needed)}", flush=True)

    eval_threads = os.cpu_count() or 4
    align_threads = max(4, eval_threads // 2)
    det = ScrfdDetector(str(DET_PATH), input_size=320)
    det.session = make_session(DET_PATH, threads=align_threads, arena=True)

    pair_images = {}
    disjoint_members = []
    with tarfile.open("build/eval/datasets/lfw.tgz", "r:gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".jpg"):
                continue
            if m.name in needed:
                if not CACHE_PATH.is_file():
                    pair_images[m.name] = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            elif not INT8_PATH.is_file():
                disjoint_members.append((m.name, tf.extractfile(m).read()))

    calib_tensors = []
    if not INT8_PATH.is_file():
        rng = random.Random(20261215)
        rng.shuffle(disjoint_members)
        for _, jpg in disjoint_members:
            if len(calib_tensors) >= 250:
                break
            im = Image.open(io.BytesIO(jpg)).convert("RGB")
            _, scores, kps = det.detect(im, threshold=0.35, content_size=320)
            if len(scores) == 0:
                continue
            crop = align_face(im, kps[int(np.argmax(scores))])
            arr = np.asarray(crop, dtype=np.float32)
            nchw = np.ascontiguousarray(((arr - 127.5) / 127.5).transpose(2, 0, 1)[None], dtype=np.float32)
            calib_tensors.append(nchw)
        print(f"Collected {len(calib_tensors)} disjoint aligned faces for INT8 calibration.", flush=True)

    build_variants(calib_tensors)

    if CACHE_PATH.is_file():
        z = np.load(CACHE_PATH, allow_pickle=False)
        aligned_keys = z["keys"].tolist()
        aligned_crops = z["crops"]
        print(f"Loaded {len(aligned_keys)} cached aligned LFW faces from {CACHE_PATH}", flush=True)
    else:
        print(f"Aligning {len(pair_images)} LFW images once with SCRFD-10G (320px, threads={align_threads})...", flush=True)
        aligned_keys = []
        crop_list = []
        missed = 0
        t0 = time.perf_counter()
        for idx, (name, im) in enumerate(sorted(pair_images.items()), start=1):
            _, scores, kps = det.detect(im, threshold=0.30, content_size=320)
            if len(scores) == 0:
                missed += 1
            else:
                aligned_keys.append(name)
                crop_list.append(np.asarray(align_face(im, kps[int(np.argmax(scores))]), dtype=np.uint8))
            if idx % 1000 == 0 or idx == len(pair_images):
                print(f"  aligned {idx}/{len(pair_images)} (kept={len(aligned_keys)}, missed={missed}, {time.perf_counter() - t0:.1f}s)...", flush=True)
        aligned_crops = np.stack(crop_list, axis=0)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE_PATH, keys=np.array(aligned_keys), crops=aligned_crops)
        print(f"Saved LFW aligned cache to {CACHE_PATH}", flush=True)

    aligned_set = set(aligned_keys)
    key_to_idx = {k: i for i, k in enumerate(aligned_keys)}
    valid_pos_pairs = [(a, b) for a, b, s in pairs if s and a in aligned_set and b in aligned_set][:150]
    valid_neg_pairs = [(a, b) for a, b, s in pairs if (not s) and a in aligned_set and b in aligned_set][:150]
    lowres_keys = sorted({k for pair in (valid_pos_pairs + valid_neg_pairs) for k in pair})
    lowres_crops = np.stack([
        np.asarray(
            Image.fromarray(aligned_crops[key_to_idx[k]])
            .resize((16, 16), Image.Resampling.BILINEAR)
            .resize((112, 112), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        for k in lowres_keys
    ], axis=0)

    variants = [("FP32", FP32_PATH), ("FP16", FP16_PATH), ("INT8", INT8_PATH)]
    fp32_vecs = None
    fp32_norms = None

    print("\n=== Latency & Size Summary (batch=1, threads=4) ===", flush=True)
    for label, path in variants:
        mb = path.stat().st_size / (1024 * 1024)
        ms_no_arena = bench_latency(path, arena=False)
        ms_arena = bench_latency(path, arena=True)
        print(f"  {label:6s} | size={mb:6.2f} MB ({path.stat().st_size:,} B) | arena=False {ms_no_arena:6.2f} ms | arena=True {ms_arena:6.2f} ms", flush=True)

    print(f"\n=== Accuracy, Raw Norm & Compatibility (batch=32, threads={eval_threads}) ===", flush=True)
    for label, path in variants:
        sess = make_session(path, threads=eval_threads, arena=True)
        t0 = time.perf_counter()
        vecs, norms = run_glint_batch(sess, aligned_keys, aligned_crops, batch_size=32)
        dt = time.perf_counter() - t0
        m = eval_lfw(pairs, vecs)
        narr = np.array([norms[k] for k in aligned_keys])
        if label == "FP32":
            fp32_vecs, fp32_norms = vecs, norms
            compat_str = "cos_vs_FP32=1.00000"
            norm_drift = 0.0
        else:
            cs = np.array([float(np.dot(fp32_vecs[k], vecs[k])) for k in aligned_keys])
            compat_str = f"cos_vs_FP32 mean={cs.mean():.5f} p05={np.quantile(cs, 0.05):.5f} min={cs.min():.5f}"
            fp32_n = np.array([fp32_norms[k] for k in aligned_keys])
            norm_drift = float(np.mean(np.abs(narr - fp32_n) / np.maximum(1e-6, fp32_n)) * 100.0)

        lr_vecs, _ = run_glint_batch(sess, lowres_keys, lowres_crops, batch_size=32)
        lr_pos = [float(np.dot(vecs[a], lr_vecs[b])) for a, b in valid_pos_pairs]
        lr_neg = [float(np.dot(vecs[a], lr_vecs[b])) for a, b in valid_neg_pairs]
        lr_msg = f"lowres_pairs={len(lr_pos)}+{len(lr_neg)}"
        if lr_pos and lr_neg:
            lp, ln = np.array(lr_pos), np.array(lr_neg)
            lr_msg += f" TAR@0%={np.mean(lp > ln.max())*100:.1f}% TAR@0.1%={np.mean(lp >= np.quantile(ln, 0.999))*100:.1f}% TAR@1%={np.mean(lp >= np.quantile(ln, 0.99))*100:.1f}%"

        print(
            f"  [{label:4s}] Acc={m['acc']*100:.3f}% (@{m['th']:.3f}) | AUC={m['auc']:.6f} | "
            f"TAR@0%={m['tar0']*100:.2f}% | TAR@0.1%={m['tar01']*100:.2f}% | TAR@1%={m['tar1']*100:.2f}%\n"
            f"         norm min={narr.min():.2f} p05={np.quantile(narr,0.05):.2f} med={np.median(narr):.2f} (drift={norm_drift:.2f}%) | "
            f"{compat_str} | {lr_msg} | total={dt:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
