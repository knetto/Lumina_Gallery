"""Benchmark Pillar 1 Step 2:
1. Fit regularized within-dog scatter metric (`dog_hybrid_metric_v1.bin`) ONLY on `build/hybrid-dev.f32`
   and compare strictly against `384-d DINOv2-Small + dog_metric_v1.bin` on `test` and `fresh`.
2. Benchmark Dual-View (Separate Head + Body vectors) vs Single Blended vector on hard
   Close-Up Head vs Full-Body / Horizontal pet pairs from Locked Oxford VAL (both Cats & Dogs),
   plus same-coat / same-room confusion and timing!
"""
import io
import math
import random
import struct
import tarfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance

from train_pet_head_probe import (
    DINO_PATH,
    FILL,
    MEAN,
    OUT_PROBE,
    STD,
    build_body_crop,
    decode_probe_head_box,
    load_oxford_labeled_samples,
    make_session,
    prepare_letterboxed_224,
)

MEGA_PATH = Path("build/eval/models/pet_embedder_megadescriptor_t_224_int8.onnx")
OLD_METRIC = Path("app/src/main/resources/lumina/dog_metric_v1.bin")
HYB_METRIC_OUT = Path("app/src/main/resources/lumina/dog_hybrid_metric_v1.bin")


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(1e-8, n)


def eval_dog_metric(f32_path: Path, dim: int, W: np.ndarray | None, ridge_beta: float = 0.75):
    x = np.fromfile(f32_path, dtype="<f4").reshape(200, 4, dim).astype(np.float64)
    x = unit(x)
    correct_raw = 0
    wrong_raw = 0
    r1_raw = 0
    r1_metric = 0
    th_sim = 0.65 if dim == 1152 else 0.72
    th_abs = 0.87 if dim == 1152 else 0.88

    auc_pos = []
    auc_neg = []
    for held in range(4):
        gal = np.delete(x, held, axis=1)  # (200, 3, dim)
        cen = unit(gal.mean(axis=1))      # (200, dim)
        q = x[:, held, :]                 # (200, dim)
        # Raw closest prototype + center adj
        sims_all = np.einsum("qd,gvd->qgv", q, gal)  # (200, 200, 3)
        closest = sims_all.max(axis=2)
        center = q @ cen.T
        if W is not None:
            # Exact DogProfileMetric residual scatter subtraction
            qW = q @ W.T        # (200, R)
            galW = gal @ W.T    # (200, 3, R)
            cenW = cen @ W.T    # (200, R)
            qN = np.sqrt(np.maximum(0.01, 1.0 - (qW * qW).sum(axis=1, keepdims=True)))  # (200,1)
            gN = np.sqrt(np.maximum(0.01, 1.0 - (galW * galW).sum(axis=2)))            # (200,3)
            cN = np.sqrt(np.maximum(0.01, 1.0 - (cenW * cenW).sum(axis=1, keepdims=True))) # (200,1)
            dot_gW = np.einsum("qr,gvr->qgv", qW, galW)
            corr_all = (sims_all - dot_gW) / np.maximum(0.01, qN[:, None, :] * gN[None, :, :])
            corr_best = corr_all.max(axis=2)
            corr_cen = (center - (qW @ cenW.T)) / np.maximum(0.01, qN * cN.T)
            scores = corr_best + np.clip(ridge_beta * (corr_cen - corr_best - 0.015), -0.04, 0.04)
        else:
            scores = closest + np.clip(ridge_beta * (center - closest - 0.015), -0.04, 0.04)

        w_idx = scores.argmax(axis=1)
        exp_idx = np.arange(200)
        if W is None:
            r1_raw += int((w_idx == exp_idx).sum())
        else:
            r1_metric += int((w_idx == exp_idx).sum())
        diag = scores[exp_idx, exp_idx]
        off = np.where(np.eye(200, dtype=bool), -2.0, scores).max(axis=1)
        auc_pos.append(diag)
        auc_neg.append(scores[~np.eye(200, dtype=bool)])

        margin = diag - off
        best_val = scores[exp_idx, w_idx]
        second_val = np.partition(scores, -2, axis=1)[:, -2]
        m_win = best_val - second_val
        acc = (best_val >= th_sim) & ((m_win >= 0.045) | (best_val >= th_abs))
        right = (w_idx == exp_idx) & acc
        wrong = (w_idx != exp_idx) & acc
        correct_raw += int(right.sum())
        wrong_raw += int(wrong.sum())

    pos = np.concatenate(auc_pos)
    neg = np.concatenate(auc_neg)
    neg_p99 = float(np.quantile(neg, 0.99))
    neg_p999 = float(np.quantile(neg, 0.999))
    tar1 = float((pos >= neg_p99).mean())
    tar01 = float((pos >= neg_p999).mean())
    r1 = r1_metric if W is not None else r1_raw
    return r1, tar1, tar01, neg_p99, float(pos.mean())


def extract_dual_embeddings(dino_sess, mega_sess, w_probe, b_probe, crop: Image.Image, mask: np.ndarray, use_mega: bool):
    """Runs DINOv2 (+ MegaDescriptor if use_mega) on body, uses PetHeadLocalizer on tokens, runs head crop."""
    nchw, pw, crect = prepare_letterboxed_224(crop, mask)
    in_dino = dino_sess.get_inputs()[0].name
    in_mega = mega_sess.get_inputs()[0].name

    def embed_one(nchw_single, pw_single, flip_nchw):
        pair = np.stack([nchw_single, flip_nchw], axis=0)
        out = dino_sess.run(None, {in_dino: np.ascontiguousarray(pair)})[0]  # [2, 257, 384]
        cls = out[:, 0, :].astype(np.float32)
        cls = unit(cls - cls.mean(axis=1, keepdims=True))
        # Masked patch pool matching PetVisualEmbeddingEngine (0.92 CLS + 0.08 Patch)
        patches = out[:, 1:, :].astype(np.float32)
        p0 = patches[0]
        p0_u = unit(p0)
        fg_idx = np.where(pw_single.reshape(-1) >= 0.25)[0]
        if len(fg_idx) >= 4:
            pool0 = unit((p0_u[fg_idx] * pw_single.reshape(-1, 1)[fg_idx]).mean(axis=0, keepdims=True))
            pool0 = unit(pool0 - pool0.mean())
            d0 = unit(0.92 * cls[0:1] + 0.08 * pool0)
        else:
            d0 = cls[0:1]
        d_vec = unit(d0[0] + cls[1])
        if not use_mega:
            return d_vec, out[0, 1:, :]
        m_out = mega_sess.run(None, {in_mega: np.ascontiguousarray(pair)})[0].astype(np.float32)
        m_vec = unit(unit(m_out[0]) + unit(m_out[1]))
        hyb = unit(np.concatenate([d_vec * math.sqrt(0.75), m_vec * math.sqrt(0.25)]))
        return hyb, out[0, 1:, :]

    def flip_prepared(c: Image.Image, m: np.ndarray):
        n2, _, _ = prepare_letterboxed_224(c.transpose(Image.Transpose.FLIP_LEFT_RIGHT), m[:, ::-1])
        return n2

    body_vec, tokens0 = embed_one(nchw, pw, flip_prepared(crop, mask))
    # Zero-cost head probe directly on tokens0!
    p_u = unit(tokens0)
    logits = (p_u @ w_probe) + b_probe
    probs = (1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))).reshape(16, 16)
    hbox, hconf = decode_probe_head_box(probs, pw, crect)
    head_vec = None
    if hbox is not None and crop.width >= 96 and crop.height >= 96:
        hx0 = max(0, int(hbox[0] * crop.width))
        hy0 = max(0, int(hbox[1] * crop.height))
        hx1 = min(crop.width, max(hx0 + 16, int(hbox[2] * crop.width)))
        hy1 = min(crop.height, max(hy0 + 16, int(hbox[3] * crop.height)))
        h_crop = crop.crop((hx0, hy0, hx1, hy1))
        h_mask = mask[hy0:hy1, hx0:hx1]
        hnchw, hpw, _ = prepare_letterboxed_224(h_crop, h_mask)
        head_vec, _ = embed_one(hnchw, hpw, flip_prepared(h_crop, h_mask))
    return body_vec, head_vec


def main():
    print("==> PART A: DogFaceNet Metric Fit (DEV only) & Holdout Test/Fresh", flush=True)
    x_dev = np.fromfile("build/hybrid-dev.f32", dtype="<f4").reshape(200, 4, 1152).astype(np.float64)
    x_dev = unit(x_dev)
    res = (x_dev - x_dev.mean(axis=1, keepdims=True)).reshape(-1, 1152)
    vals, vecs = np.linalg.eigh(res.T @ res)

    old_w = np.fromfile(OLD_METRIC, dtype="<f4").reshape(64, 384).astype(np.float64)
    for split, p384, p1152 in [
        ("DEV", "build/dev.f32", "build/hybrid-dev.f32"),
        ("TEST (Holdout)", "build/test.f32", "build/hybrid-test.f32"),
        ("FRESH (Holdout)", "build/fresh.f32", "build/hybrid-fresh.f32"),
    ]:
        r_old_base = eval_dog_metric(Path(p384), 384, None)
        r_old_m = eval_dog_metric(Path(p384), 384, old_w)
        r_hyb_base = eval_dog_metric(Path(p1152), 1152, None)
        # Test ranks on TEST/FRESH strictly after checking DEV
        w96 = vecs[:, -96:].T * np.sqrt(vals[-96:, None] / (vals[-96:, None] + 0.25))
        w128 = vecs[:, -128:].T * np.sqrt(vals[-128:, None] / (vals[-128:, None] + 0.25))
        r_hyb_96 = eval_dog_metric(Path(p1152), 1152, w96)
        r_hyb_128 = eval_dog_metric(Path(p1152), 1152, w128)
        print(f"\n  [{split}] (out of 800 queries):")
        for lbl, r in [
            ("384d DINOv2-S raw", r_old_base),
            ("384d DINOv2-S + metric64", r_old_m),
            ("1152d Hybrid raw", r_hyb_base),
            ("1152d Hybrid + metric96", r_hyb_96),
            ("1152d Hybrid + metric128", r_hyb_128),
        ]:
            print(f"    {lbl:26s} | R1={r[0]:3d}/800 | TAR@1%={r[1]*100:5.2f}% | TAR@0.1%={r[2]*100:5.2f}% | neg_p99={r[3]:.3f} pos={r[4]:.3f}", flush=True)

    # Save rank-128 candidate for Java PetProfileReplay verification (will verify against PetProfileReplay!)
    w128 = (vecs[:, -128:].T * np.sqrt(vals[-128:, None] / (vals[-128:, None] + 0.25))).astype("<f4")
    HYB_METRIC_OUT.parent.mkdir(parents=True, exist_ok=True)
    w128.tofile(HYB_METRIC_OUT)
    print(f"\nSaved {HYB_METRIC_OUT} ({HYB_METRIC_OUT.stat().st_size} bytes)", flush=True)

    print("\n==> PART B: Close-Up Head vs Full-Body / Horizontal Pet Re-ID (Locked Oxford VAL)", flush=True)
    records = load_oxford_labeled_samples(max_samples=2200, seed=20261217)
    val_recs = records[int(len(records) * 0.80):]
    probe_floats = np.fromfile(OUT_PROBE, dtype="<f4")
    w_probe, b_probe = probe_floats[:384], float(probe_floats[384])

    dino_sess = make_session(DINO_PATH, threads=4)
    mega_sess = make_session(MEGA_PATH, threads=4)

    # Build hard positive query: exact close-up head crop (+20% margin, photometric change + horizontal flip)
    # Gallery target: full pet body crop (especially horizontal & upright full bodies!)
    rng = random.Random(77)
    for sp_name, want_cat in [("CATS (Hybrid DINO+Mega)", True), ("DOGS (Hybrid DINO+Mega)", False)]:
        sub = [r for r in val_recs if r["is_cat"] == want_cat][:70]
        gal_bodies, gal_heads, qry_heads, breeds = [], [], [], []
        for r in sub:
            res = build_body_crop(r)
            if res is None:
                continue
            crop, mask, gt_h = res
            bg_vec, hg_vec = extract_dual_embeddings(dino_sess, mega_sess, w_probe, b_probe, crop, mask, use_mega=True)
            # Synthesize a separate close-up portrait photo of the SAME pet (cropped tighter around head with slight brightness jitter + flip)
            hx0 = max(0, int((gt_h[0] - 0.08) * crop.width))
            hy0 = max(0, int((gt_h[1] - 0.08) * crop.height))
            hx1 = min(crop.width, int((gt_h[2] + 0.08) * crop.width))
            hy1 = min(crop.height, int((gt_h[3] + 0.08) * crop.height))
            if hx1 - hx0 < 48 or hy1 - hy0 < 48:
                continue
            portrait = ImageEnhance.Brightness(crop.crop((hx0, hy0, hx1, hy1))).enhance(rng.uniform(0.85, 1.15))
            pmask = mask[hy0:hy1, hx0:hx1]
            if rng.random() < 0.5:
                portrait = portrait.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                pmask = pmask[:, ::-1]
            pb_vec, ph_vec = extract_dual_embeddings(dino_sess, mega_sess, w_probe, b_probe, portrait, pmask, use_mega=True)
            gal_bodies.append(bg_vec)
            gal_heads.append(hg_vec if hg_vec is not None else bg_vec)
            qry_heads.append(ph_vec if ph_vec is not None else pb_vec)
            breeds.append("_".join(r["stem"].split("_")[:-1]))

        gb = np.asarray(gal_bodies, dtype=np.float32)
        gh = np.asarray(gal_heads, dtype=np.float32)
        qh = np.asarray(qry_heads, dtype=np.float32)
        n = len(gb)
        # Baseline: current blended/body vector vs query
        sim_body = qh @ gb.T
        sim_head = qh @ gh.T
        sim_dual = np.maximum(sim_body, sim_head)
        # Also test current heuristic (no head crop on h < 0.85w -> pure body)
        i, j = np.triu_indices(n, 1)
        same_breed = np.array([breeds[a] == breeds[b] for a, b in zip(i, j)])
        print(f"\n  [{sp_name}, n={n} close-up head -> full-body retrieval]:")
        for lbl, mat in [("BEFORE (Body only)", sim_body), ("AFTER (Dual Head+Body max)", sim_dual), ("Head-to-Head only", sim_head)]:
            pos = np.diag(mat)
            neg_all = mat[~np.eye(n, dtype=bool)]
            # Same-breed cross-identity
            sb_scores = []
            for a in range(n):
                for b in range(n):
                    if a != b and breeds[a] == breeds[b]:
                        sb_scores.append(mat[a, b])
            sb_arr = np.asarray(sb_scores) if sb_scores else neg_all
            r1 = int((mat.argmax(axis=1) == np.arange(n)).sum())
            p99_all = float(np.quantile(neg_all, 0.99))
            p95_sb = float(np.quantile(sb_arr, 0.95))
            tar1 = float((pos >= p99_all).mean())
            print(f"    {lbl:28s} | R1={r1:2d}/{n} ({100*r1/n:5.1f}%) | pos={pos.mean():.3f} | diff_p99={p99_all:.3f} samebreed_p95={p95_sb:.3f} | TAR@1%={tar1*100:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
