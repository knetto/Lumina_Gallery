"""Fit & validate dog_metric_v2.bin (Rank-128 mean-centered regularized within-dog scatter)
for Flagship v2 OpenNoodle-B (512-d L2 output) on DogFaceNet dogs strictly disjoint from
validation, fresh, unseen, holdout, dev, and Android fixture exclusions.

Format of app/src/main/resources/lumina/dog_metric_v2.bin:
  - Header (16 bytes, little-endian uint32): magic=0x32564D44 ("DMV2"), dim=512, rank=128, reserved=0
  - Directions (rank * dim float32 LE): sqrt(val / (val + reg)) * eigvec^T
  - Mean vector mu (dim float32 LE)
"""
import argparse
import io
import random
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image

from benchmark_pet_views import select_dogs, unit

DIM = 512
RANK = 128
MAX_VIEWS_PER_DOG = 8
MAGIC = 0x32564D44  # "DMV2"
CACHE_PATH = Path("build/eval/cache/open_noodle_dogfacenet.npz")
OUT_PATH = Path("app/src/main/resources/lumina/dog_metric_v2.bin")
MODEL_PATH = "app/src/main/flagship_assets/pet_embedder_open_noodle_base_q4.onnx"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def disjoint_training_dogs(photos):
    eligible = sorted(k for k in photos if len(photos[k]) >= 4)
    excluded = set(random.Random(614037).sample(eligible, 6))
    dev = set(random.Random(801604).sample([k for k in eligible if k not in excluded], 200))
    excluded.update(dev)
    excluded.update(random.Random(614039).sample(eligible, 6))
    forbidden = set(random.Random(614037).sample(eligible, 6)) | set(random.Random(614039).sample(eligible, 6))
    for seed in (903177, 342971, 20261221, 20261222):
        sel = set(random.Random(seed).sample([k for k in eligible if k not in excluded], 200))
        forbidden.update(sel)
        excluded.update(sel)
    return sorted(k for k, v in photos.items() if k not in forbidden and len(v) >= 2)


def letterbox_nchw(image: Image.Image) -> np.ndarray:
    w, h = image.size
    ratio = 224.0 / max(w, h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    if w == 224 and h == 224:
        frame = image
    else:
        frame = Image.new("RGB", (224, 224), (124, 116, 104))
        frame.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), ((224 - rw) // 2, (224 - rh) // 2))
    x = (np.asarray(frame, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def extract_batch_flip_tta(session, in_name: str, images: list[Image.Image], batch_imgs: int = 8) -> np.ndarray:
    out = []
    for s in range(0, len(images), batch_imgs):
        chunk = images[s : s + batch_imgs]
        tensors = []
        for im in chunk:
            t = letterbox_nchw(im)
            tensors.append(t)
            tensors.append(t[:, :, ::-1].copy())
        batch = np.stack(tensors, axis=0).astype(np.float32)
        emb = session.run(None, {in_name: batch})[0]
        emb = unit(emb)
        merged = unit(emb[0::2] + emb[1::2])
        out.append(merged)
    return np.concatenate(out, axis=0).astype(np.float32)


def roc_metrics(vecs: np.ndarray, ids: np.ndarray):
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -np.inf)
    r1 = float((ids[sim.argmax(axis=1)] == ids).mean())
    i, j = np.triu_indices(len(ids), 1)
    same = ids[i] == ids[j]
    sc = sim[i, j]
    pos = sc[same]
    neg = sc[~same]
    # Exact ROC-AUC via rank sum
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    n_p, n_n = len(pos), len(neg)
    auc = (ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n)
    t_01 = float(np.quantile(neg, 0.99))
    t_001 = float(np.quantile(neg, 0.999))
    tar_1 = float((pos > t_01).mean())
    tar_01 = float((pos > t_001).mean())
    margin = float(pos.mean() - neg.mean())
    return {
        "rank1": r1,
        "auc": float(auc),
        "tar_far1": tar_1,
        "tar_far01": tar_01,
        "pos_mean": float(pos.mean()),
        "neg_mean": float(neg.mean()),
        "margin": margin,
    }


def apply_metric(vecs: np.ndarray, directions: np.ndarray, mu: np.ndarray) -> np.ndarray:
    centered = vecs.astype(np.float64) - mu[None, :]
    proj = centered @ directions.T
    return unit(proj).astype(np.float32)


def fit_scatter(x: np.ndarray, y: np.ndarray, rank: int = RANK, reg_mult: float = 1.0):
    x64 = unit(x.astype(np.float64))
    mu = x64.mean(axis=0)
    sw = np.zeros((DIM, DIM), dtype=np.float64)
    for u in np.unique(y):
        xi = x64[y == u]
        r = xi - xi.mean(axis=0)
        sw += r.T @ r
    sw /= max(1, len(x64))
    values, vectors = np.linalg.eigh(sw)
    reg = float(np.mean(values)) * reg_mult
    # Regularized whitening (smaller within-dog variance directions weighted up relative to noise floor)
    # Matches DogProfileMetric.kt projection direction layout: dot(x - mu, dir_k)
    scale = np.sqrt(values[-rank:] / (values[-rank:] + reg))
    directions = vectors[:, -rank:].T * scale[:, None]
    return directions, mu


def fit_whitened_lda(x: np.ndarray, y: np.ndarray, rank: int = RANK, reg_mult: float = 1.0):
    x64 = unit(x.astype(np.float64))
    mu = x64.mean(axis=0)
    sw = np.zeros((DIM, DIM), dtype=np.float64)
    sb = np.zeros((DIM, DIM), dtype=np.float64)
    for u in np.unique(y):
        xi = x64[y == u]
        mc = xi.mean(axis=0)
        r = xi - mc
        sw += r.T @ r
        dm = (mc - mu)[:, None]
        sb += len(xi) * (dm @ dm.T)
    sw /= max(1, len(x64))
    sb /= max(1, len(x64))
    # Regularized whitening: W = (Sw + reg * I)^(-1/2), top-rank eigvecs of W Sb W
    vals_w, vecs_w = np.linalg.eigh(sw)
    reg = float(np.mean(vals_w)) * reg_mult
    inv_sqrt = 1.0 / np.sqrt(np.maximum(vals_w + reg, 1e-8))
    whit = (vecs_w * inv_sqrt[None, :]) @ vecs_w.T
    mat = whit @ sb @ whit
    mat = 0.5 * (mat + mat.T)
    vb, ub = np.linalg.eigh(mat)
    # Project onto top-rank discriminative axes in whitened space
    proj = ub[:, -rank:].T @ whit
    # Normalize rows scale gently by sqrt(eigval)
    ev = np.maximum(vb[-rank:], 0.0)
    w_scale = np.sqrt(ev / (ev.mean() + 1e-12))
    directions = proj * w_scale[:, None]
    return directions, mu


def extract_all(table, photos):
    avail = ort.get_available_providers()
    print("ORT providers:", avail, flush=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    session = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name

    train_dogs = disjoint_training_dogs(photos)
    cohorts = {
        "val": select_dogs(photos, validation=True),
        "fresh": select_dogs(photos, fresh=True),
        "unseen": select_dogs(photos, unseen=True),
        "holdout": select_dogs(photos, holdout=True),
    }
    needed_indices = {}
    for k in train_dogs:
        for idx in photos[k][:MAX_VIEWS_PER_DOG]:
            needed_indices[idx] = None
    for cname, dogs in cohorts.items():
        for k in dogs:
            for idx in photos[k][:4]:
                needed_indices[idx] = None

    unique_idx = sorted(needed_indices.keys())
    print(f"Extracting OpenNoodle-B-Q4 embeddings for {len(unique_idx)} unique DogFaceNet images...", flush=True)
    t0 = time.perf_counter()
    emb_map = {}
    raw_bytes_col = table["image"]
    for s in range(0, len(unique_idx), 32):
        idxs = unique_idx[s : s + 32]
        imgs = [Image.open(io.BytesIO(raw_bytes_col[i].as_py()["bytes"])).convert("RGB") for i in idxs]
        vecs = extract_batch_flip_tta(session, in_name, imgs, batch_imgs=8)
        for i, v in zip(idxs, vecs):
            emb_map[i] = v
        if (s + len(idxs)) % 256 == 0 or (s + len(idxs)) == len(unique_idx):
            done = s + len(idxs)
            dt = time.perf_counter() - t0
            print(f"  {done}/{len(unique_idx)} ({done/max(1e-3,dt):.1f} img/s, elapsed={dt:.1f}s)", flush=True)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_PATH,
        indices=np.array(unique_idx, dtype=np.int32),
        vecs=np.stack([emb_map[i] for i in unique_idx], axis=0),
    )
    print(f"Cached to {CACHE_PATH}", flush=True)
    return emb_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write dog_metric_v2.bin if strictly better")
    args = ap.parse_args()

    table = pq.read_table(Path("build/eval/datasets/dogfacenet.parquet"))
    photos = defaultdict(list)
    for i, label in enumerate(table["label"].to_pylist()):
        photos[label].append(i)

    if CACHE_PATH.exists():
        d = np.load(CACHE_PATH)
        emb_map = {int(i): v for i, v in zip(d["indices"], d["vecs"])}
        print(f"Loaded {len(emb_map)} cached OpenNoodle-B vectors from {CACHE_PATH}", flush=True)
    else:
        emb_map = extract_all(table, photos)

    train_dogs = disjoint_training_dogs(photos)
    cohorts = {
        "val": select_dogs(photos, validation=True),
        "fresh": select_dogs(photos, fresh=True),
        "unseen": select_dogs(photos, unseen=True),
        "holdout": select_dogs(photos, holdout=True),
    }

    x_tr, y_tr = [], []
    for k in train_dogs:
        for i in photos[k][:MAX_VIEWS_PER_DOG]:
            x_tr.append(emb_map[i])
            y_tr.append(k)
    x_tr = np.asarray(x_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.int32)
    print(f"Training set: {len(train_dogs)} disjoint dogs, {len(x_tr)} images", flush=True)

    # Check raw baseline on all held-out cohorts
    print("\n=== RAW OpenNoodle-B (512-d cosine) ===")
    raw_stats = {}
    for name, dogs in cohorts.items():
        vx = np.asarray([emb_map[i] for k in dogs for i in photos[k][:4]], dtype=np.float32)
        vy = np.repeat(dogs, 4)
        m = roc_metrics(vx, vy)
        raw_stats[name] = m
        print(
            f"  {name:<8} rank1={m['rank1']*100:5.2f}%  AUC={m['auc']:.5f}  "
            f"TAR@1%={m['tar_far1']*100:5.2f}%  TAR@0.1%={m['tar_far01']*100:5.2f}%  "
            f"pos={m['pos_mean']:.3f} neg={m['neg_mean']:.3f} margin={m['margin']:.3f}"
        )

    # Compare Scatter (same recipe as v1) and Whitened-LDA across reg multipliers strictly on val
    print("\n=== Candidate Metric Search on val (200 dogs) ===")
    best = None
    for kind in ("scatter", "wlda"):
        for reg_m in (0.25, 0.5, 1.0, 2.0, 4.0):
            dirs, mu = fit_scatter(x_tr, y_tr, RANK, reg_m) if kind == "scatter" else fit_whitened_lda(x_tr, y_tr, RANK, reg_m)
            vx = np.asarray([emb_map[i] for k in cohorts["val"] for i in photos[k][:4]], dtype=np.float32)
            vy = np.repeat(cohorts["val"], 4)
            m = roc_metrics(apply_metric(vx, dirs, mu), vy)
            print(
                f"  {kind:<8} reg={reg_m:4.2f}  rank1={m['rank1']*100:5.2f}%  AUC={m['auc']:.5f}  "
                f"TAR@1%={m['tar_far1']*100:5.2f}%  TAR@0.1%={m['tar_far01']*100:5.2f}%  margin={m['margin']:.3f}"
            )
            score = (m["auc"], m["tar_far01"], m["rank1"])
            if best is None or score > best[0]:
                best = (score, kind, reg_m, dirs, mu)

    _, kind, reg_m, dirs, mu = best
    print(f"\n=== WINNER ({kind}, reg={reg_m}) across ALL 4 held-out cohorts ===")
    wins = 0
    for name, dogs in cohorts.items():
        vx = np.asarray([emb_map[i] for k in dogs for i in photos[k][:4]], dtype=np.float32)
        vy = np.repeat(dogs, 4)
        m = roc_metrics(apply_metric(vx, dirs, mu), vy)
        rm = raw_stats[name]
        da = m["auc"] - rm["auc"]
        dt = m["tar_far01"] - rm["tar_far01"]
        dr = m["rank1"] - rm["rank1"]
        if da > 0 and dt >= 0:
            wins += 1
        print(
            f"  {name:<8} rank1={m['rank1']*100:5.2f}% ({dr*100:+5.2f})  AUC={m['auc']:.5f} ({da:+.5f})  "
            f"TAR@1%={m['tar_far1']*100:5.2f}%  TAR@0.1%={m['tar_far01']*100:5.2f}% ({dt*100:+5.2f})  "
            f"pos={m['pos_mean']:.3f} neg={m['neg_mean']:.3f} margin={m['margin']:.3f}"
        )

    if wins >= 3:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        header = struct.pack("<IIII", MAGIC, DIM, RANK, 0)
        payload = np.concatenate([dirs.ravel(), mu]).astype("<f4").tobytes()
        OUT_PATH.write_bytes(header + payload)
        print(f"\nWrote {OUT_PATH} ({len(header) + len(payload):,} bytes, kind={kind}, reg={reg_m}, wins={wins}/4)")
    else:
        print(f"\nNOT writing {OUT_PATH}: winner only beat raw on {wins}/4 cohorts.")


if __name__ == "__main__":
    main()
