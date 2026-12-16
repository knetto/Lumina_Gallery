"""Evaluate Hybrid Animal Re-ID (75% DINOv2-Small-INT8 zc + 25% MegaDescriptor-T-224-INT8 raw, 1,152-d)
vs DINOv2-Small-INT8 alone (384-d) on:
  - Oxford Cats (71 cats, 6 breeds) & Oxford Dogs (72 dogs, 6 breeds)
  - COCO Val Birds (50 birds)
  - DogFaceNet DEV (200 dogs x 4), TEST (200 dogs x 4), and FRESH (200 dogs x 4)
Exports build/hybrid-{dev,test,fresh}.f32 (1152 floats per view) for PetProfileReplay.java.
"""
import io
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path("tools").resolve()))
from benchmark_pet_views import select_dogs, unit  # noqa: E402
from export_and_bench_megadescriptor import (  # noqa: E402
    ASSETS_DINO,
    OUT_DIR,
    augment_pet_view,
    eval_dog_split,
    fuse_body_head,
    load_coco_birds,
    load_oxford_crops,
    make_session,
)

MEGA_INT8 = OUT_DIR / "pet_embedder_megadescriptor_t_224_int8.onnx"
MEAN_IMNET = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD_IMNET = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FILL_IMNET = (124, 116, 104)
W_DINO = math.sqrt(0.75)
W_MEGA = math.sqrt(0.25)


def prep_nchw_pair(im: Image.Image) -> np.ndarray:
    w, h = im.size
    ratio = 224 / max(w, h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    frame = Image.new("RGB", (224, 224), FILL_IMNET)
    frame.paste(im.resize((rw, rh), Image.Resampling.BILINEAR), ((224 - rw) // 2, (224 - rh) // 2))
    x = (np.asarray(frame, dtype=np.float32) / 255.0 - MEAN_IMNET) / STD_IMNET
    return np.stack([x, x[:, ::-1]]).transpose(0, 3, 1, 2).astype(np.float32)


def batch_embed(sess, images: list[Image.Image], zero_center: bool, chunk_imgs: int = 8) -> np.ndarray:
    in_name = sess.get_inputs()[0].name
    out_vecs = []
    for i in range(0, len(images), chunk_imgs):
        sub = images[i:i + chunk_imgs]
        pairs = np.concatenate([prep_nchw_pair(im) for im in sub], axis=0)
        out = sess.run(None, {in_name: np.ascontiguousarray(pairs)})[0]
        feat = out[:, 0] if out.ndim == 3 else out
        feat = feat.reshape(len(sub), 2, -1).astype(np.float32)
        if zero_center:
            feat = feat - feat.mean(axis=-1, keepdims=True)
        v = unit(unit(feat).sum(axis=1))
        out_vecs.append(v)
    return np.concatenate(out_vecs, axis=0)


def fuse_hybrid(dino_vecs: np.ndarray, mega_vecs: np.ndarray) -> np.ndarray:
    return unit(np.concatenate([dino_vecs * W_DINO, mega_vecs * W_MEGA], axis=1)).astype(np.float32)


def main():
    dino = make_session(ASSETS_DINO, threads=4)
    mega = make_session(MEGA_INT8, threads=4)

    # Verify batch chunking matches batch=2 numerically
    test_im = Image.new("RGB", (224, 224), (100, 140, 180))
    v_b1 = batch_embed(mega, [test_im, test_im], zero_center=False, chunk_imgs=1)
    v_b8 = batch_embed(mega, [test_im, test_im], zero_center=False, chunk_imgs=8)
    assert np.max(np.abs(v_b1 - v_b8)) < 1e-4, "Batch parity mismatch!"

    print("==> 1. Oxford Cats, Oxford Dogs & COCO Birds (w_mega=0.00 vs 0.25)...", flush=True)
    oxford = load_oxford_crops()
    ox_cats = [r for r in oxford if r[2]]
    ox_dogs = [r for r in oxford if not r[2]]
    birds = load_coco_birds(60)
    for label, grp, is_ox in [("Oxford-CAT", ox_cats, True), ("Oxford-DOG", ox_dogs, True), ("COCO-BIRD", birds, False)]:
        base_ims = [r[-1] for r in grp]
        aug_ims = [augment_pet_view(im, idx) for idx, im in enumerate(base_ims)]
        d_b, d_a = batch_embed(dino, base_ims, True), batch_embed(dino, aug_ims, True)
        m_b, m_a = batch_embed(mega, base_ims, False), batch_embed(mega, aug_ims, False)
        h_b, h_a = fuse_hybrid(d_b, m_b), fuse_hybrid(d_a, m_a)
        for mname, vb, va in [("DINOv2-S", d_b, d_a), ("Hybrid(75/25)", h_b, h_a)]:
            same = (vb * va).sum(1)
            i, j = np.triu_indices(len(grp), 1)
            sc = (vb @ vb.T)[i, j]
            if is_ox:
                br = [r[1] for r in grp]
                sb = np.array([br[a] == br[b] for a, b in zip(i, j)])
                diff_scores = sc[sb]
                dtag = "diff_samebreed"
            else:
                diff_scores = sc
                dtag = "diff_bird"
            p95, p99 = np.quantile(diff_scores, 0.95), np.quantile(diff_scores, 0.99)
            print(
                f"  [{label:10s}] {mname:14s} | same_aug={same.mean():.3f} (p10={np.quantile(same, 0.1):.3f}) | "
                f"{dtag} p95={p95:.3f} p99={p99:.3f} | gap={same.mean()-p99:+.3f}",
                flush=True,
            )

    print("\n==> 2. DogFaceNet DEV / TEST / FRESH (200 dogs x 4 each)...", flush=True)
    table = pq.read_table("build/eval/datasets/dogfacenet.parquet")
    photos = defaultdict(list)
    for idx, lbl in enumerate(table["label"].to_pylist()):
        photos[lbl].append(idx)

    for split_name, keys, fname in [
        ("DEV", select_dogs(photos, False, False), "build/hybrid-dev.f32"),
        ("TEST", select_dogs(photos, True, False), "build/hybrid-test.f32"),
        ("FRESH", select_dogs(photos, fresh=True), "build/hybrid-fresh.f32"),
    ]:
        t0 = time.perf_counter()
        bodies, heads, ids = [], [], []
        for k in keys:
            for idx in photos[k][:4]:
                raw = table["image"][idx].as_py()
                im = Image.open(io.BytesIO(raw["bytes"] if isinstance(raw, dict) else raw)).convert("RGB")
                w, h = im.size
                bodies.append(im)
                heads.append(im.crop((int(0.11 * w), 0, int(0.89 * w), int(0.68 * h))))
                ids.append(k)
        ids = np.array(ids)
        db, dh = batch_embed(dino, bodies, True), batch_embed(dino, heads, True)
        mb, mh = batch_embed(mega, bodies, False), batch_embed(mega, heads, False)
        v_dino = fuse_body_head(db, dh)
        v_hyb = fuse_body_head(fuse_hybrid(db, mb), fuse_hybrid(dh, mh))
        v_hyb.astype("<f4").tofile(fname)
        print(f"  -- {split_name} ({time.perf_counter()-t0:.1f}s) -> saved {fname} --", flush=True)
        eval_dog_split(v_dino, ids, f"{split_name} DINOv2-Small")
        eval_dog_split(v_hyb, ids, f"{split_name} Hybrid(75/25)")


if __name__ == "__main__":
    main()
