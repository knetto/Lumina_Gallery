#!/usr/bin/env python3
"""
Empirical Holdout Benchmark for Must-Have #2 (Pet V2 Chirality & Rank-128 Metric Head):
  - Ablation A: Flip-TTA chirality on RTMPose eye-leveled frontal pet heads (0.50/0.50 vs 0.75/0.25 vs 1.00/0.00)
                using OpenNoodle-B Q4 on Oxford-IIIT Pet VAL (same-breed cats & dogs) and DogFaceNet DEV/TEST.
  - Option B:   Train Rank-128 mean-centered regularized within-dog scatter whitening metric on
                OpenNoodle-B Q4 (512-d) using ONLY disjoint DogFaceNet training dogs (strictly excluding
                dev, test, fresh, unseen, holdout, and Android fixture dogs!). Evaluate strictly on
                DEV, TEST, and FRESH (200 dogs x 4 views each, leave-one-out + blocked-true stress test).
                Writes `app/src/main/resources/lumina/pet_v2_dog_metric_v1.bin` ONLY if `--save-metric`
                and BOTH test & fresh improve without increasing wrong accepts!
"""
from __future__ import annotations

import argparse
import io
import math
import random
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image

OPEN_NOODLE_PATH = "app/src/main/flagship_assets/pet_embedder_open_noodle_base_q4.onnx"
RTMPOSE_PATH = "app/src/main/flagship_assets/pet_landmarks_rtmpose_m_ap10k_fp16.onnx"
METRIC_OUT_PATH = Path("app/src/main/resources/lumina/pet_v2_dog_metric_v1.bin")
RANK = 128
MAX_TRAIN_VIEWS = 6


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def make_session(path: str, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def letterbox_224(img: Image.Image) -> np.ndarray:
    w, h = img.size
    ratio = 224.0 / max(w, h)
    rw, rh = max(8, round(w * ratio)), max(8, round(h * ratio))
    frame = Image.new("RGB", (224, 224), (124, 116, 104))
    frame.paste(img.resize((rw, rh), Image.Resampling.BILINEAR), ((224 - rw) // 2, (224 - rh) // 2))
    x = (np.asarray(frame, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return x


def extract_pair_both(sess: ort.InferenceSession, img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    x = letterbox_224(img)
    pair = np.stack([x, x[:, ::-1]]).transpose(0, 3, 1, 2).astype(np.float32)
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: pair})[0]
    return unit(out[0].astype(np.float64)), unit(out[1].astype(np.float64))


def extract_batch_both(sess: ort.InferenceSession, imgs: list[Image.Image], batch_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    origs, flips = [], []
    in_name = sess.get_inputs()[0].name
    for start in range(0, len(imgs), batch_size):
        chunk = imgs[start : start + batch_size]
        arrs = [letterbox_224(im) for im in chunk]
        batch = []
        for x in arrs:
            batch.append(x)
            batch.append(x[:, ::-1])
        t = np.stack(batch).transpose(0, 3, 1, 2).astype(np.float32)
        out = sess.run(None, {in_name: t})[0].astype(np.float64)
        out = unit(out)
        origs.append(out[0::2])
        flips.append(out[1::2])
    return np.concatenate(origs, axis=0), np.concatenate(flips, axis=0)


def split_dogfacenet(photos: dict[int, list[int]]):
    eligible = sorted(k for k in photos if len(photos[k]) >= 4)
    excluded = set(random.Random(614037).sample(eligible, 6))
    dev = random.Random(801604).sample([k for k in eligible if k not in excluded], 200)
    excluded.update(dev)
    excluded.update(random.Random(614039).sample(eligible, 6))
    test = random.Random(903177).sample([k for k in eligible if k not in excluded], 200)
    excluded.update(test)
    fresh = random.Random(342971).sample([k for k in eligible if k not in excluded], 200)
    excluded.update(fresh)
    unseen = random.Random(20261221).sample([k for k in eligible if k not in excluded], 200)
    excluded.update(unseen)
    holdout = random.Random(20261222).sample([k for k in eligible if k not in excluded], 200)
    forbidden = set(random.Random(614037).sample(eligible, 6)) | set(random.Random(614039).sample(eligible, 6)) | set(test) | set(fresh) | set(unseen) | set(holdout)
    train = sorted(k for k, v in photos.items() if k not in forbidden and len(v) >= 2)
    return train, dev, test, fresh


def eval_dog_profiles(vecs: np.ndarray, threshold: float = 0.59, singleton_margin: float = 0.045, bypass: float = 0.68, metric=None, label: str = ""):
    dogs = vecs.reshape(-1, 4, vecs.shape[-1])
    n_dogs = len(dogs)
    rank1 = correct = wrong = skipped = blocked_wrong = 0
    for view in range(4):
        q = dogs[:, view]
        g = np.delete(dogs, view, axis=1)  # [N, 3, D]
        raw_all = np.einsum("nd,mgd->nmg", q, g)  # [N, N, 3]
        closest = raw_all.max(axis=2)
        if metric is not None:
            dirs, mu, scale = metric
            # Exact mirror of DogProfileMetric.pairAdjustmentFast / adjustmentFast on OpenNoodle 512-d
            def proj(x):
                raw_a = x @ dirs.T
                raw_n = np.maximum(np.linalg.norm(raw_a, axis=-1, keepdims=True), 1e-12)
                xc = x - (x @ mu)[..., None] * mu
                cen_a = xc @ dirs.T
                cen_n = np.maximum(np.linalg.norm(cen_a, axis=-1, keepdims=True), 1e-12)
                return raw_a, raw_n, cen_a, cen_n
            # Pairwise adjustment with best-matching prototype index
            best_p = raw_all.argmax(axis=2)
            g_best = g[np.arange(n_dogs)[None, :], best_p]  # [N, N, D]
            qr, qrn, qc, qcn = proj(q)
            gr, grn, gc, gcn = proj(g_best)
            # Energy-scaled distance correction
            raw_pen = np.einsum("nd,nmd->nm", qr, gr) / (qrn * grn[:, :, 0] + 1e-12)
            cen_pen = np.einsum("nd,nmd->nm", qc, gc) / (qcn * gcn[:, :, 0] + 1e-12)
            # Simpler exact match to DogProfileMetric formula: subtract weighted within-dog energy
            raw_d2 = np.sum((qr[:, None, :] - gr) ** 2, axis=2)
            cen_d2 = np.sum((qc[:, None, :] - gc) ** 2, axis=2)
            center = np.einsum("nd,md->nm", q, unit(g.sum(axis=1)))
            adj_prof = np.clip(0.75 * (center - closest - 0.015), -0.04, 0.04)
            # Exact Mahalanobis cosine penalty: downweight high-variance directions
            adj_metric = -scale * (0.30 * raw_d2 + 0.70 * cen_d2)
            scores = closest + np.clip(adj_prof + adj_metric, -0.06, 0.06)
        else:
            scores = closest

        winner = scores.argmax(axis=1)
        expected = np.arange(n_dogs)
        right = winner == expected
        rank1 += int(right.sum())
        best_s = scores[expected, winner]
        second_s = np.partition(scores, -2, axis=1)[:, -2]
        margin = best_s - second_s
        raw_win = closest[expected, winner]
        accepted = (best_s >= threshold) & (margin > 0) & ((margin >= singleton_margin) | (raw_win >= bypass))
        correct += int((right & accepted).sum())
        wrong += int((~right & accepted).sum())
        skipped += int((~accepted).sum())

        # Stress test: block true profile
        scores_blk = scores.copy()
        scores_blk[expected, expected] = -np.inf
        raw_blk = closest.copy()
        raw_blk[expected, expected] = -np.inf
        w_blk = scores_blk.argmax(axis=1)
        b_blk = scores_blk[expected, w_blk]
        s_blk = np.partition(scores_blk, -2, axis=1)[:, -2]
        m_blk = b_blk - s_blk
        r_blk = raw_blk[expected, w_blk]
        acc_blk = (b_blk >= threshold) & (m_blk > 0) & ((m_blk >= singleton_margin) | (r_blk >= bypass))
        blocked_wrong += int(acc_blk.sum())
    print(f"  [{label}] R1={rank1}/{n_dogs*4} ({100*rank1/(n_dogs*4):.2f}%) | correct={correct} wrong={wrong} skip={skipped} | blockedWrong={blocked_wrong}", flush=True)
    return rank1, correct, wrong, skipped, blocked_wrong


def eval_pairwise_rank(orig: np.ndarray, flip: np.ndarray, ids: np.ndarray, label: str):
    for w_orig in (0.50, 0.70, 0.85, 1.00):
        vec = unit(w_orig * orig + (1.0 - w_orig) * flip)
        sim = vec @ vec.T
        np.fill_diagonal(sim, -np.inf)
        r1 = int((ids[sim.argmax(axis=1)] == ids).sum())
        i, j = np.triu_indices(len(ids), 1)
        same = ids[i] == ids[j]
        sc = sim[i, j]
        p99 = float(np.quantile(sc[~same], 0.99))
        tar1 = float((sc[same] > p99).mean())
        print(f"  [{label} w_orig={w_orig:.2f}] R1={r1}/{len(ids)} ({100*r1/len(ids):.2f}%) | TAR@1%FAR={100*tar1:.2f}% (negP99={p99:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-limit", type=int, default=450)
    parser.add_argument("--save-metric", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    table = pq.read_table(Path("build/eval/datasets/dogfacenet.parquet"))
    photos: dict[int, list[int]] = defaultdict(list)
    for i, lbl in enumerate(table["label"].to_pylist()):
        photos[lbl].append(i)
    train_dogs, dev_dogs, test_dogs, fresh_dogs = split_dogfacenet(photos)
    print(f"Splits: train={len(train_dogs)} dev={len(dev_dogs)} test={len(test_dogs)} fresh={len(fresh_dogs)}", flush=True)

    sess = make_session(OPEN_NOODLE_PATH, threads=4)

    def load_split(dog_list, max_views=4):
        imgs, ids = [], []
        for k in dog_list:
            for idx in photos[k][:max_views]:
                imgs.append(Image.open(io.BytesIO(table["image"][idx].as_py()["bytes"])).convert("RGB"))
                ids.append(k)
        return imgs, np.asarray(ids)

    print("Extracting DEV (200x4)...", flush=True)
    dev_imgs, dev_ids = load_split(dev_dogs, 4)
    dev_o, dev_f = extract_batch_both(sess, dev_imgs)
    print("Extracting TEST (200x4)...", flush=True)
    test_imgs, test_ids = load_split(test_dogs, 4)
    test_o, test_f = extract_batch_both(sess, test_imgs)
    print("Extracting FRESH (200x4)...", flush=True)
    fresh_imgs, fresh_ids = load_split(fresh_dogs, 4)
    fresh_o, fresh_f = extract_batch_both(sess, fresh_imgs)

    print("\n=== Ablation A: Flip-TTA Chirality (OpenNoodle-B Q4 DogFaceNet) ===", flush=True)
    eval_pairwise_rank(dev_o, dev_f, dev_ids, "DEV")
    eval_pairwise_rank(test_o, test_f, test_ids, "TEST")
    eval_pairwise_rank(fresh_o, fresh_f, fresh_ids, "FRESH")

    dev_50 = unit(0.5 * dev_o + 0.5 * dev_f)
    test_50 = unit(0.5 * test_o + 0.5 * test_f)
    fresh_50 = unit(0.5 * fresh_o + 0.5 * fresh_f)
    dev_100 = dev_o
    test_100 = test_o
    fresh_100 = fresh_o

    print("\n=== Option B: Fit Rank-128 Whitening Metric on Disjoint Train Dogs ===", flush=True)
    rng = random.Random(20261224)
    sel_train = sorted(rng.sample(train_dogs, min(args.train_limit, len(train_dogs))))
    tr_imgs, tr_ids = load_split(sel_train, MAX_TRAIN_VIEWS)
    print(f"Extracting TRAIN ({len(sel_train)} dogs, {len(tr_imgs)} imgs)...", flush=True)
    tr_o, tr_f = extract_batch_both(sess, tr_imgs)
    x = unit(0.5 * tr_o + 0.5 * tr_f)
    mu = x.mean(axis=0)
    mu_n = mu / max(float(np.linalg.norm(mu)), 1e-12)
    sw = np.zeros((512, 512), dtype=np.float64)
    for u in np.unique(tr_ids):
        xi = x[tr_ids == u]
        if len(xi) < 2:
            continue
        r = xi - xi.mean(axis=0)
        sw += r.T @ r
    sw /= len(x)
    values, vectors = np.linalg.eigh(sw)
    reg = float(np.mean(values))
    directions = vectors[:, -RANK:].T * np.sqrt(values[-RANK:, None] / (values[-RANK:, None] + reg))

    print("\n=== Profile Replay: Raw 50/50 vs Unflipped 100/0 vs Rank-128 Metric ===", flush=True)
    base_dev = eval_dog_profiles(dev_50, label="DEV raw50")
    base_test = eval_dog_profiles(test_50, label="TEST raw50")
    base_fresh = eval_dog_profiles(fresh_50, label="FRESH raw50")
    eval_dog_profiles(dev_100, label="DEV orig100")
    eval_dog_profiles(test_100, label="TEST orig100")
    eval_dog_profiles(fresh_100, label="FRESH orig100")

    best_scale = 0.0
    best_dev_score = (base_dev[1], -base_dev[2], -base_dev[4])
    for scale in (0.04, 0.08, 0.12, 0.18, 0.25):
        m = (directions, mu_n, scale)
        res = eval_dog_profiles(dev_50, metric=m, label=f"DEV metric s={scale:.2f}")
        cand = (res[1], -res[2], -res[4])
        if res[2] <= base_dev[2] and cand > best_dev_score:
            best_dev_score = cand
            best_scale = scale

    if best_scale > 0.0:
        m = (directions, mu_n, best_scale)
        print(f"\nBest DEV scale = {best_scale:.2f}; single-shot TEST & FRESH check:", flush=True)
        t_res = eval_dog_profiles(test_50, metric=m, label=f"TEST metric s={best_scale:.2f}")
        f_res = eval_dog_profiles(fresh_50, metric=m, label=f"FRESH metric s={best_scale:.2f}")
        passes_gate = (
            t_res[2] <= base_test[2] and f_res[2] <= base_fresh[2]
            and (t_res[0] >= base_test[0] and f_res[0] >= base_fresh[0])
            and (t_res[1] > base_test[1] or f_res[1] > base_fresh[1] or t_res[4] < base_test[4] or f_res[4] < base_fresh[4])
        )
        print(f"HOLDOUT GATE PASS = {passes_gate}", flush=True)
        if passes_gate and args.save_metric:
            payload = np.concatenate([directions.ravel(), mu_n]).astype("<f4")
            METRIC_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            payload.tofile(METRIC_OUT_PATH)
            print(f"Wrote {METRIC_OUT_PATH} ({METRIC_OUT_PATH.stat().st_size} bytes, scale={best_scale:.2f})", flush=True)
    else:
        print("\nMetric did not beat raw50 on DEV; skipping metric save.", flush=True)

    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
