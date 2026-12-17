"""Train and strictly benchmark a zero-cost DINOv2-patch Pet Head Localizer on Oxford-IIIT Pet.

Zero extra neural forward passes on Android: operates directly on the 16x16x384 spatial patch
tokens already produced by `pet_embedder_dinov2_small_int8.onnx` during whole-body embedding.

Splits strictly 80% TRAIN / 20% LOCKED VAL by photo stem (seed 20261217), fits ONLY on TRAIN,
and evaluates BEFORE (`computeMaskAnchoredHeadCropRect`, skipped when h < 0.85 * w) vs AFTER
across all aspect ratios including horizontal/lying pets on LOCKED VAL.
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
from PIL import Image

DINO_PATH = Path("app/src/main/flagship_assets/pet_embedder_dinov2_small_int8.onnx")
OXFORD_IMAGES = Path("build/eval/datasets/oxford_images.tar.gz")
OXFORD_ANNOT = Path("build/eval/datasets/oxford_annotations.tar.gz")
OUT_PROBE = Path("app/src/main/resources/lumina/pet_head_probe_v1.bin")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FILL = (124, 116, 104)

CAT_PREFIXES = (
    "Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair", "Egyptian_Mau",
    "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue", "Siamese", "Sphynx",
)


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def load_oxford_labeled_samples(max_samples: int = 2400, seed: int = 20261217):
    xml_data = {}
    trimap_bytes = {}
    img_bytes = {}

    with tarfile.open(OXFORD_ANNOT, "r:gz") as tf:
        for m in tf.getmembers():
            name = m.name
            base = Path(name).name
            if base.startswith("._"):
                continue
            if name.startswith("annotations/xmls/") and name.endswith(".xml"):
                xml_data[Path(name).stem] = tf.extractfile(m).read()
            elif name.startswith("annotations/trimaps/") and name.endswith(".png"):
                trimap_bytes[Path(name).stem] = tf.extractfile(m).read()

    with tarfile.open(OXFORD_IMAGES, "r:gz") as tf:
        for m in tf.getmembers():
            name = m.name
            base = Path(name).name
            if base.startswith("._") or not name.endswith(".jpg"):
                continue
            stem = Path(name).stem
            if stem in xml_data and stem in trimap_bytes:
                img_bytes[stem] = tf.extractfile(m).read()

    stems = sorted(img_bytes.keys())
    rng = random.Random(seed)
    rng.shuffle(stems)
    if len(stems) > max_samples:
        stems = stems[:max_samples]

    records = []
    for stem in stems:
        root = ET.fromstring(xml_data[stem])
        obj = root.find("object")
        if obj is None:
            continue
        bb = obj.find("bndbox")
        if bb is None:
            continue
        xmin = float(bb.findtext("xmin"))
        ymin = float(bb.findtext("ymin"))
        xmax = float(bb.findtext("xmax"))
        ymax = float(bb.findtext("ymax"))
        if xmax <= xmin + 8 or ymax <= ymin + 8:
            continue
        is_cat = any(stem.startswith(p + "_") for p in CAT_PREFIXES)
        records.append({
            "stem": stem,
            "is_cat": is_cat,
            "head_px": (xmin, ymin, xmax, ymax),
            "img_bytes": img_bytes[stem],
            "trimap_bytes": trimap_bytes[stem],
        })
    return records


def build_body_crop(rec, pad_frac: float = 0.08):
    im = Image.open(io.BytesIO(rec["img_bytes"])).convert("RGB")
    tri = Image.open(io.BytesIO(rec["trimap_bytes"]))
    tri_arr = np.asarray(tri)
    if tri_arr.shape[:2] != (im.height, im.width):
        tri = tri.resize((im.width, im.height), Image.Resampling.NEAREST)
        tri_arr = np.asarray(tri)

    # Trimap: 1=fg, 2=bg, 3=border -> soft alpha ~ [0..1]
    fg_mask = np.where(tri_arr == 1, 1.0, np.where(tri_arr == 3, 0.55, 0.0)).astype(np.float32)
    ys, xs = np.where(tri_arr != 2)
    if len(xs) < 64 or len(ys) < 64:
        return None
    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
    by0, by1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = bx1 - bx0, by1 - by0
    hx0, hy0, hx1, hy1 = rec["head_px"]

    # Include head box in body crop as YOLO11m-seg does (pad 8%)
    cx0 = max(0, int(min(bx0, hx0) - bw * pad_frac))
    cy0 = max(0, int(min(by0, hy0) - bh * pad_frac))
    cx1 = min(im.width, int(max(bx1, hx1) + bw * pad_frac))
    cy1 = min(im.height, int(max(by1, hy1) + bh * pad_frac))
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < 64 or ch < 64:
        return None

    crop = im.crop((cx0, cy0, cx1, cy1))
    mask = fg_mask[cy0:cy1, cx0:cx1]
    # Head coordinates normalized inside crop [0..1]
    nhx0 = np.clip((hx0 - cx0) / cw, 0.0, 1.0)
    nhy0 = np.clip((hy0 - cy0) / ch, 0.0, 1.0)
    nhx1 = np.clip((hx1 - cx0) / cw, 0.0, 1.0)
    nhy1 = np.clip((hy1 - cy0) / ch, 0.0, 1.0)
    if nhx1 - nhx0 < 0.08 or nhy1 - nhy0 < 0.08:
        return None
    return crop, mask, (float(nhx0), float(nhy0), float(nhx1), float(nhy1))


def prepare_letterboxed_224(crop: Image.Image, mask: np.ndarray):
    sw, sh = crop.size
    aspect = max(sw / max(1, sh), sh / max(1, sw))
    if aspect <= 1.12:
        dx, dy, dw, dh = 0, 0, 224, 224
        frame = crop.resize((224, 224), Image.Resampling.BILINEAR)
    else:
        scale = 224.0 / max(sw, sh)
        dw = max(8, min(224, int(sw * scale + 0.5)))
        dh = max(8, min(224, int(sh * scale + 0.5)))
        dx = (224 - dw) // 2
        dy = (224 - dh) // 2
        frame = Image.new("RGB", (224, 224), FILL)
        frame.paste(crop.resize((dw, dh), Image.Resampling.BILINEAR), (dx, dy))

    mh, mw = mask.shape
    alpha = np.zeros((224, 224), dtype=np.float32)
    yy = np.clip(((np.arange(dh) / max(1, dh)) * mh).astype(np.int32), 0, mh - 1)
    xx = np.clip(((np.arange(dw) / max(1, dw)) * mw).astype(np.int32), 0, mw - 1)
    sub_m = mask[yy[:, None], xx[None, :]]
    sub_a = np.where(sub_m >= 0.55, 1.0, np.clip((sub_m - 0.18) / 0.37, 0.0, 1.0)).astype(np.float32)
    alpha[dy:dy + dh, dx:dx + dw] = sub_a

    arr = (np.asarray(frame, dtype=np.float32) / 255.0 - MEAN) / STD
    nchw = (arr * alpha[:, :, None]).transpose(2, 0, 1).astype(np.float32)

    # 16x16 patch weights
    patch_w = alpha.reshape(16, 14, 16, 14).mean(axis=(1, 3))
    return nchw, patch_w, (dx / 224.0, dy / 224.0, (dx + dw) / 224.0, (dy + dh) / 224.0)


def batch_extract_patches(sess, nchws):
    in_name = sess.get_inputs()[0].name
    all_p = []
    for i in range(0, len(nchws), 16):
        x = np.ascontiguousarray(np.stack(nchws[i:i + 16], axis=0))
        out = sess.run(None, {in_name: x})[0]  # [B, 257, 384]
        patches = out[:, 1:, :].astype(np.float32)  # [B, 256, 384]
        norms = np.linalg.norm(patches, axis=-1, keepdims=True)
        patches = patches / np.maximum(1e-6, norms)
        all_p.append(patches)
    return np.concatenate(all_p, axis=0)


def box_iou(a, b):
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = ua + ub - inter
    return inter / denom if denom > 1e-8 else 0.0


def current_kotlin_head_heuristic(crop_w: int, crop_h: int, mask: np.ndarray):
    """Exact replica of PetVisualEmbeddingEngine current gate & computeMaskAnchoredHeadCropRect."""
    if crop_w < 120 or crop_h < 120 or crop_h < crop_w * 0.85:
        return None
    mh, mw = mask.shape
    ys, xs = np.where(mask >= 0.35)
    if len(xs) < max(8, int(mh * mw * 0.06)):
        return (0.11, 0.0, 0.89, 0.68)
    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    if (max_x - min_x + 1) / mw < 0.14 or (max_y - min_y + 1) / mh < 0.14:
        return (0.11, 0.0, 0.89, 0.68)
    upper_end_y = int(min_y + (max_y - min_y) * 0.62)
    ys_u, xs_u = np.where(mask[min_y:upper_end_y + 1, min_x:max_x + 1] >= 0.35)
    if len(xs_u) < 6:
        h_min_x, h_max_x = min_x, max_x
    else:
        h_min_x = min_x + int(xs_u.min())
        h_max_x = min_x + int(xs_u.max())
    if h_max_x <= h_min_x:
        h_min_x, h_max_x = min_x, max_x
    raw_l = h_min_x / mw
    raw_r = (h_max_x + 1) / mw
    raw_t = min_y / mh
    raw_b = (upper_end_y + 1) / mh
    pad_x = (raw_r - raw_l) * 0.12
    pad_y = (raw_b - raw_t) * 0.10
    l = max(0.0, raw_l - pad_x)
    r = min(1.0, raw_r + pad_x)
    t = max(0.0, raw_t - pad_y)
    b = min(1.0, raw_b + pad_y)
    if r - l < 0.42:
        cx = 0.5 * (l + r)
        l = max(0.0, min(1.0 - 0.42, cx - 0.21))
        r = min(1.0, l + 0.42)
    if b - t < 0.42:
        cy = 0.5 * (t + b)
        t = max(0.0, min(1.0 - 0.42, cy - 0.21))
        b = min(1.0, t + 0.42)
    return (l, t, r, b)


def decode_probe_head_box(probs_16x16: np.ndarray, patch_w: np.ndarray, content_rect,
                          thresh_frac: float = 0.52, min_conf: float = 0.35):
    """Decodes normalized head FaceBox inside original crop [0..1] from 16x16 head probs."""
    cdx0, cdy0, cdx1, cdy1 = content_rect
    cw_span = max(1e-4, cdx1 - cdx0)
    ch_span = max(1e-4, cdy1 - cdy0)

    scores = np.where(patch_w >= 0.12, probs_16x16, 0.0)
    max_p = float(scores.max())
    if max_p < min_conf:
        return None, max_p

    # Threshold relative to peak (clamped above 0.28) to isolate the single strongest head component
    cut = max(0.28, max_p * thresh_frac)
    active = scores >= cut
    # Keep connected cluster around argmax peak so distant collar/tail noise is ignored
    py0, px0 = np.unravel_index(np.argmax(scores), (16, 16))
    visited = np.zeros((16, 16), dtype=bool)
    stack = [(int(py0), int(px0))]
    visited[py0, px0] = True
    comp = []
    while stack:
        y, x = stack.pop()
        comp.append((y, x, float(scores[y, x])))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < 16 and 0 <= nx < 16 and not visited[ny, nx] and active[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))

    ys = [p[0] for p in comp]
    xs = [p[1] for p in comp]
    # Convert 16x16 patch cells back into un-letterboxed crop [0..1]
    l224 = min(xs) / 16.0
    r224 = (max(xs) + 1) / 16.0
    t224 = min(ys) / 16.0
    b224 = (max(ys) + 1) / 16.0

    nl = np.clip((l224 - cdx0) / cw_span, 0.0, 1.0)
    nr = np.clip((r224 - cdx0) / cw_span, 0.0, 1.0)
    nt = np.clip((t224 - cdy0) / ch_span, 0.0, 1.0)
    nb = np.clip((b224 - cdy0) / ch_span, 0.0, 1.0)

    # Gentle symmetrical padding (~10%) and safe minimum span (>= 0.24)
    bw = nr - nl
    bh = nb - nt
    nl = max(0.0, nl - bw * 0.08)
    nr = min(1.0, nr + bw * 0.08)
    nt = max(0.0, nt - bh * 0.08)
    nb = min(1.0, nb + bh * 0.08)
    if nr - nl < 0.24:
        cx = 0.5 * (nl + nr)
        nl = max(0.0, min(1.0 - 0.24, cx - 0.12))
        nr = min(1.0, nl + 0.24)
    if nb - nt < 0.24:
        cy = 0.5 * (nt + nb)
        nt = max(0.0, min(1.0 - 0.24, cy - 0.12))
        nb = min(1.0, nt + 0.24)
    return (float(nl), float(nt), float(nr), float(nb)), max_p


def fit_logistic_probe(X: np.ndarray, y: np.ndarray, l2: float = 25.0):
    """Fits regularized logistic regression using L-BFGS-like Newton / closed-form Ridge + IRWLS."""
    # Fast IRLS (10 steps) in numpy, exact L2-regularized logistic regression
    N, D = X.shape
    w = np.zeros(D, dtype=np.float64)
    b = float(np.log((y.mean() + 1e-4) / (1.0 - y.mean() + 1e-4)))
    I_reg = l2 * np.eye(D + 1, dtype=np.float64)
    I_reg[-1, -1] = 1e-4
    X_aug = np.concatenate([X.astype(np.float64), np.ones((N, 1), dtype=np.float64)], axis=1)
    theta = np.append(w, b)
    for _ in range(12):
        logits = np.clip(X_aug @ theta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        wt = np.maximum(1e-6, p * (1.0 - p))
        grad = X_aug.T @ (p - y) + I_reg @ theta
        H = (X_aug * wt[:, None]).T @ X_aug + I_reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-4:
            break
    return theta[:-1].astype(np.float32), float(theta[-1])


def main():
    t0 = time.perf_counter()
    print("==> Loading Oxford-IIIT Pet annotations + trimaps...", flush=True)
    records = load_oxford_labeled_samples(max_samples=2200, seed=20261217)
    print(f"Loaded {len(records)} labeled pet photos (cats={sum(r['is_cat'] for r in records)}, dogs={sum(not r['is_cat'] for r in records)})", flush=True)

    # Strict 80/20 split BEFORE any augmentation/crop extraction
    n_train = int(len(records) * 0.80)
    train_recs = records[:n_train]
    val_recs = records[n_train:]

    sess = make_session(DINO_PATH, threads=4)

    def build_dataset(recs):
        items = []
        nchws = []
        for r in recs:
            res = build_body_crop(r)
            if res is None:
                continue
            crop, mask, gt_head = res
            nchw, pw, crect = prepare_letterboxed_224(crop, mask)
            nchws.append(nchw)
            items.append({
                "stem": r["stem"],
                "is_cat": r["is_cat"],
                "crop_w": crop.width,
                "crop_h": crop.height,
                "mask": mask,
                "gt_head": gt_head,
                "patch_w": pw,
                "content_rect": crect,
            })
        patches = batch_extract_patches(sess, nchws)  # [M, 256, 384]
        return items, patches

    print("==> Extracting TRAIN patches...", flush=True)
    tr_items, tr_patches = build_dataset(train_recs)
    print("==> Extracting LOCKED VAL patches...", flush=True)
    va_items, va_patches = build_dataset(val_recs)
    print(f"Prepared TRAIN={len(tr_items)} crops, LOCKED VAL={len(va_items)} crops", flush=True)

    # Build patch-level binary targets for TRAIN
    X_list, y_list = [], []
    for i, it in enumerate(tr_items):
        pw = it["patch_w"]
        cdx0, cdy0, cdx1, cdy1 = it["content_rect"]
        hx0, hy0, hx1, hy1 = it["gt_head"]
        # Convert gt_head inside crop -> letterboxed 224 [0..1]
        lx0 = cdx0 + hx0 * (cdx1 - cdx0)
        ly0 = cdy0 + hy0 * (cdy1 - cdy0)
        lx1 = cdx0 + hx1 * (cdx1 - cdx0)
        ly1 = cdy0 + hy1 * (cdy1 - cdy0)
        for py in range(16):
            cy = (py + 0.5) / 16.0
            for px in range(16):
                if pw[py, px] < 0.25:
                    continue
                cx = (px + 0.5) / 16.0
                in_head = (lx0 <= cx <= lx1) and (ly0 <= cy <= ly1)
                X_list.append(tr_patches[i, py * 16 + px])
                y_list.append(1.0 if in_head else 0.0)
    X_tr = np.asarray(X_list, dtype=np.float32)
    y_tr = np.asarray(y_list, dtype=np.float64)
    print(f"Training linear DINOv2 patch head probe on {len(y_tr)} foreground patches (pos={y_tr.mean()*100:.1f}%)...", flush=True)

    # Select regularization / decode threshold ONLY on TRAIN 5-fold (actually just fit on X_tr with L2=25.0)
    w, b = fit_logistic_probe(X_tr, y_tr, l2=25.0)

    # Measure inference speed of probe on 1,000 samples
    val_logits = np.einsum("nkd,d->nk", va_patches, w) + b
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -20.0, 20.0)))

    # Pure probe compute benchmark
    sample_p = va_patches[0]
    t_b0 = time.perf_counter()
    for _ in range(1000):
        _ = sample_p @ w + b
    probe_ms = (time.perf_counter() - t_b0)  # ms per single crop (1000 runs)

    # Evaluate BEFORE vs AFTER on LOCKED VAL
    def eval_group(mask_fn, name):
        b_ious, a_ious = [], []
        b_hit50, a_hit50 = 0, 0
        b_avail, a_avail = 0, 0
        n = 0
        for i, it in enumerate(va_items):
            if not mask_fn(it):
                continue
            n += 1
            gt = it["gt_head"]
            b_box = current_kotlin_head_heuristic(it["crop_w"], it["crop_h"], it["mask"])
            if b_box is not None:
                b_avail += 1
                iou = box_iou(b_box, gt)
                b_ious.append(iou)
                if iou >= 0.50:
                    b_hit50 += 1
            else:
                b_ious.append(0.0)

            a_box, _ = decode_probe_head_box(val_probs[i].reshape(16, 16), it["patch_w"], it["content_rect"])
            if a_box is not None:
                a_avail += 1
                iou = box_iou(a_box, gt)
                a_ious.append(iou)
                if iou >= 0.50:
                    a_hit50 += 1
            else:
                a_ious.append(0.0)

        print(
            f"  [{name:22s} n={n:3d}] BEFORE: avail={b_avail:3d} ({100*b_avail/max(1,n):5.1f}%) mIoU={np.mean(b_ious):.3f} R@0.50={b_hit50:3d} ({100*b_hit50/max(1,n):5.1f}%) | "
            f"AFTER: avail={a_avail:3d} ({100*a_avail/max(1,n):5.1f}%) mIoU={np.mean(a_ious):.3f} R@0.50={a_hit50:3d} ({100*a_hit50/max(1,n):5.1f}%)",
            flush=True,
        )
        return np.mean(b_ious), b_hit50 / max(1, n), np.mean(a_ious), a_hit50 / max(1, n)

    print(f"\n==> LOCKED OXFORD VAL RESULTS (n={len(va_items)}, probe compute={probe_ms:.3f} ms/crop):", flush=True)
    b_iou_all, b_r50_all, a_iou_all, a_r50_all = eval_group(lambda it: True, "ALL VAL")
    eval_group(lambda it: it["is_cat"], "CATS VAL")
    eval_group(lambda it: not it["is_cat"], "DOGS VAL")
    eval_group(lambda it: it["crop_h"] < it["crop_w"] * 0.85, "HORIZONTAL (h<0.85w)")
    eval_group(lambda it: it["crop_h"] >= it["crop_w"] * 0.85, "UPRIGHT (h>=0.85w)")

    OUT_PROBE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PROBE, "wb") as f:
        f.write(struct.pack("<385f", *w.tolist(), float(b)))
    print(f"\nSaved {OUT_PROBE} ({OUT_PROBE.stat().st_size} bytes) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
