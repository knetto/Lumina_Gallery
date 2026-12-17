"""Benchmark Pillar 2 (People Grouping) strictly on real COCO/LFW/user photos:
  Part A: 32-dim HSV torso histogram vs 384-d DINOv2-Small-INT8 Masked Body Re-ID (+"DVT1" int8 parity)
          on same-photo different people vs augmented/cropped same person + Boat dark-shirt companions.
  Part B: GlintR100 FP16 vs AdaFace IR-50 vs Dual-Model Consensus across Clean, 24px, 16px, & Sunglasses LFW.
  Part C: Multi-mode / degraded / adversarial-order LFW clustering BEFORE vs AFTER alpha-QE refinement.
"""
import io
import json
import math
import random
import tarfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageEnhance

from train_pet_head_probe import DINO_PATH, FILL, MEAN, STD, make_session

GLINT_PATH = Path("app/src/main/flagship_assets/glintr100_fp16.onnx")
ADAFACE_PATH = Path("build/eval/models/adaface_ir_50.onnx")
SCRFD_PATH = Path("app/src/main/flagship_assets/face_detection_scrfd_10g.onnx")
COCO_VAL_ZIP = Path("build/coco-val.zip")
COCO_INST_ZIP = Path("build/coco-instances.zip")
LFW_TGZ = Path("build/eval/datasets/lfw.tgz")
LFW_PAIRS = Path("build/eval/datasets/lfw_pairs.txt")


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(1e-8, n)


def exact_kotlin_hsv_torso(crop: Image.Image, mask: np.ndarray | None) -> np.ndarray:
    """Exact replica of FaceClusteringEngine.computeTorsoClothingDescriptor (32-dim)."""
    im = crop.resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if mask is not None:
        m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        use_mask = (m >= 0.30).sum() * 5 >= 1024
    else:
        m = None
        use_mask = False
    hist = np.zeros(32, dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    for y in range(32):
        off = 0 if y < 16 else 16
        for x in range(32):
            mw = 1.0
            if use_mask:
                mv = float(m[y, x])
                if mv < 0.30:
                    continue
                mw = min(1.0, max(0.30, mv))
            nx = (x + 0.5) / 32.0
            dx = abs(nx - 0.5) * 2.0
            sw = min(1.0, max(0.25, 1.15 - dx * 0.75)) * mw
            r, g, b = float(arr[y, x, 0]), float(arr[y, x, 1]), float(arr[y, x, 2])
            mx_c, mn_c = max(r, g, b), min(r, g, b)
            d = mx_c - mn_c
            sat = d / mx_c if mx_c > 1e-4 else 0.0
            cf = min(1.0, max(0.0, (sat - 0.12) / 0.10)) if mx_c >= 0.10 else 0.0
            if cf > 0:
                if d <= 1e-5:
                    h = 0.0
                elif mx_c == r:
                    h = 60.0 * (((g - b) / d) % 6.0)
                elif mx_c == g:
                    h = 60.0 * (((b - r) / d) + 2.0)
                else:
                    h = 60.0 * (((r - g) / d) + 4.0)
                if h < 0:
                    h += 360.0
                hp = (h / 36.0) % 10.0
                b0 = int(hp) % 10
                b1 = (b0 + 1) % 10
                f1 = hp - b0
                cw = sw * cf * (0.45 + sat * 0.85)
                hist[off + b0] += cw * (1.0 - f1)
                hist[off + b1] += cw * f1
            if cf < 1.0:
                gb = 10 if luma[y, x] < 0.22 else (11 if luma[y, x] < 0.48 else (12 if luma[y, x] < 0.76 else 13))
                hist[off + gb] += sw * (1.0 - cf) * 0.85
    for y in range(1, 31):
        off = 0 if y < 16 else 16
        for x in range(1, 31):
            mw = min(1.0, max(0.30, float(m[y, x]))) if (use_mask and m[y, x] >= 0.30) else (0.0 if use_mask else 1.0)
            if mw == 0.0:
                continue
            nx = (x + 0.5) / 32.0
            sw = min(1.0, max(0.25, 1.15 - abs(nx - 0.5) * 1.5)) * mw
            hist[off + 14] += abs(float(luma[y, x + 1] - luma[y, x - 1])) * sw * 0.35
            hist[off + 15] += abs(float(luma[y + 1, x] - luma[y - 1, x])) * sw * 0.35
    return unit(hist)


def extract_dino_body(sess: ort.InferenceSession, crop: Image.Image, mask: np.ndarray | None) -> np.ndarray:
    sw, sh = crop.size
    scale = 224.0 / max(sw, sh)
    dw = max(8, min(224, int(sw * scale + 0.5)))
    dh = max(8, min(224, int(sh * scale + 0.5)))
    dx = (224 - dw) // 2
    dy = (224 - dh) // 2
    frame = Image.new("RGB", (224, 224), FILL)
    frame.paste(crop.resize((dw, dh), Image.Resampling.BILINEAR), (dx, dy))
    alpha = np.zeros((224, 224), dtype=np.float32)
    if mask is not None:
        m_res = np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        alpha[dy:dy + dh, dx:dx + dw] = np.where(m_res >= 0.55, 1.0, np.clip((m_res - 0.18) / 0.37, 0.0, 1.0))
    else:
        alpha[dy:dy + dh, dx:dx + dw] = 1.0
    arr = (np.asarray(frame, dtype=np.float32) / 255.0 - MEAN) / STD
    nchw = (arr * alpha[:, :, None]).transpose(2, 0, 1)[None].astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(nchw)})[0][0]
    cls = unit((out[0] - out[0].mean()).astype(np.float32))
    pw = alpha.reshape(16, 14, 16, 14).mean(axis=(1, 3)).reshape(-1)
    fg = np.where(pw >= 0.25)[0]
    if len(fg) >= 4:
        pu = unit(out[1:][fg].astype(np.float32))
        pool = unit((pu * pw[fg, None]).mean(axis=0))
        pool = unit(pool - pool.mean())
        return unit(0.92 * cls + 0.08 * pool)
    return cls


def part_a_body_reid():
    print("==> PART A: 32-dim HSV Torso vs 384-d DINOv2 Masked Body Re-ID (COCO val2017 multi-person)", flush=True)
    dino = make_session(DINO_PATH, threads=4)
    with zipfile.ZipFile(COCO_INST_ZIP) as zf:
        inst = json.loads(zf.read("annotations/instances_val2017.json"))
    by_img = defaultdict(list)
    for ann in inst["annotations"]:
        if ann["category_id"] == 1 and not ann.get("iscrowd", 0):
            x, y, w, h = ann["bbox"]
            if w >= 60 and h >= 90 and isinstance(ann.get("segmentation"), list):
                by_img[ann["image_id"]].append(ann)

    img_meta = {im["id"]: im for im in inst["images"]}
    multi_imgs = [iid for iid, anns in by_img.items() if len(anns) >= 2]
    random.Random(20261217).shuffle(multi_imgs)
    multi_imgs = multi_imgs[:70]

    hsv_pos, hsv_neg = [], []
    dino_pos, dino_neg = [], []
    dino_int8_cos = []
    latencies = []
    rng = random.Random(42)

    with zipfile.ZipFile(COCO_VAL_ZIP) as vzf:
        for iid in multi_imgs:
            fname = f"val2017/{img_meta[iid]['file_name']}"
            im = Image.open(io.BytesIO(vzf.read(fname))).convert("RGB")
            iw, ih = im.size
            anns = by_img[iid][:4]
            crops_h, crops_d = [], []
            for ann in anns:
                x, y, w, h = ann["bbox"]
                # Upper-body / torso region (matching smartphone portrait framing)
                ux0 = max(0, int(x))
                uy0 = max(0, int(y + h * 0.12))
                ux1 = min(iw, int(x + w))
                uy1 = min(ih, int(y + h * 0.72))
                if ux1 - ux0 < 40 or uy1 - uy0 < 48:
                    continue
                mask_full = Image.new("L", (iw, ih), 0)
                draw = ImageDraw.Draw(mask_full)
                for poly in ann["segmentation"]:
                    if len(poly) >= 6:
                        draw.polygon([(poly[k], poly[k + 1]) for k in range(0, len(poly), 2)], fill=255)
                m_crop = np.asarray(mask_full.crop((ux0, uy0, ux1, uy1)), dtype=np.float32) / 255.0
                c_img = im.crop((ux0, uy0, ux1, uy1))
                hv = exact_kotlin_hsv_torso(c_img, m_crop)
                t0 = time.perf_counter()
                dv = extract_dino_body(dino, c_img, m_crop)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                crops_h.append(hv)
                crops_d.append(dv)

                # Test int8 quantization fidelity matching "DVT1" (signed int8 scaled by 127/maxAbs)
                scale = 127.0 / max(1e-4, float(np.max(np.abs(dv))))
                q = np.clip(np.round(dv * scale), -127, 127).astype(np.int8)
                dv_q = unit(q.astype(np.float32))
                dino_int8_cos.append(float(dv @ dv_q))

                # Synthesize same-person second frame: shifted crop, scale jitter, lighting + H-flip
                cw, ch = c_img.size
                sx0 = int(cw * rng.uniform(0.03, 0.10))
                sy0 = int(ch * rng.uniform(0.03, 0.10))
                sx1 = int(cw * rng.uniform(0.90, 0.97))
                sy1 = int(ch * rng.uniform(0.88, 0.97))
                aug = ImageEnhance.Brightness(c_img.crop((sx0, sy0, sx1, sy1))).enhance(rng.uniform(0.78, 1.22))
                aug = ImageEnhance.Color(aug).enhance(rng.uniform(0.85, 1.15))
                m_aug = m_crop[sy0:sy1, sx0:sx1]
                if rng.random() < 0.6:
                    aug = aug.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    m_aug = m_aug[:, ::-1]
                hsv_pos.append(float(hv @ exact_kotlin_hsv_torso(aug, m_aug)))
                dino_pos.append(float(dv @ extract_dino_body(dino, aug, m_aug)))

            for a in range(len(crops_h)):
                for b in range(a + 1, len(crops_h)):
                    hsv_neg.append(float(crops_h[a] @ crops_h[b]))
                    dino_neg.append(float(crops_d[a] @ crops_d[b]))

    for lbl, p, n in [("BEFORE 32-d HSV Torso", hsv_pos, hsv_neg), ("AFTER 384-d DINOv2 Body", dino_pos, dino_neg)]:
        pa, na = np.array(p), np.array(n)
        p95, p99 = float(np.quantile(na, 0.95)), float(np.quantile(na, 0.99))
        tar1 = float((pa >= p99).mean())
        tar5 = float((pa >= p95).mean())
        print(
            f"  [{lbl:24s}] pos={pa.mean():.3f} (p10={np.quantile(pa,0.1):.3f}) | "
            f"same_photo_diff p95={p95:.3f} p99={p99:.3f} | TAR@5%={tar5*100:5.1f}% TAR@1%={tar1*100:5.1f}%",
            flush=True,
        )
    print(f"  DINOv2 int8 'DVT1' parity: min_cos={min(dino_int8_cos):.5f}, med_latency={np.median(latencies):.1f} ms/crop", flush=True)


def scrfd_align_and_warp(scrfd_sess, rgb_img: Image.Image):
    """Lightweight face box + 5-pt alignment using bundled scrfd_10g on 250x250 LFW images."""
    w, h = rgb_img.size
    side = 320
    scale = side / max(w, h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(rgb_img.resize((nw, nh), Image.Resampling.BILINEAR), (0, 0))
    inp = (np.asarray(canvas, dtype=np.float32) - 127.5) / 128.0
    nchw = inp.transpose(2, 0, 1)[None].astype(np.float32)
    outs = scrfd_sess.run(None, {scrfd_sess.get_inputs()[0].name: nchw})
    # Pick highest-score face across strides 8,16,32 (outputs sorted: 3 scores, 3 bboxes, 3 kps)
    best_sc, best_kps = -1.0, None
    strides = [8, 16, 32]
    for s_idx, st in enumerate(strides):
        sc = outs[s_idx][:, 0]
        idx = int(np.argmax(sc))
        if float(sc[idx]) > best_sc:
            best_sc = float(sc[idx])
            fw = side // st
            ay, ax = divmod(idx // 2, fw)
            cx, cy = ax * st, ay * st
            kps = outs[s_idx + 6][idx].reshape(5, 2) * st
            kps[:, 0] += cx
            kps[:, 1] += cy
            best_kps = kps / scale
    if best_sc < 0.45 or best_kps is None:
        return None
    # Similarity transform onto InsightFace 112x112 canonical landmarks
    dst = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
    src = best_kps.astype(np.float32)
    # Solve Procrustes similarity A * src + t ~= dst
    mu_s, mu_d = src.mean(0), dst.mean(0)
    ds, dd = src - mu_s, dst - mu_d
    num_a = (ds[:, 0] * dd[:, 0] + ds[:, 1] * dd[:, 1]).sum()
    num_b = (ds[:, 0] * dd[:, 1] - ds[:, 1] * dd[:, 0]).sum()
    den = (ds * ds).sum() + 1e-8
    a, b = num_a / den, num_b / den
    # Inverse warp for PIL.AFFINE: map (x', y') -> (x, y)
    s2 = a * a + b * b + 1e-8
    ia, ib = a / s2, -b / s2
    tx = mu_s[0] - (ia * mu_d[0] - ib * mu_d[1])
    ty = mu_s[1] - (ib * mu_d[0] + ia * mu_d[1])
    return rgb_img.transform((112, 112), Image.Transform.AFFINE, (ia, -ib, tx, ib, ia, ty), Image.Resampling.BILINEAR)


def add_sunglasses(crop112: Image.Image) -> Image.Image:
    out = crop112.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    draw.rectangle([18, 38, 51, 61], fill=(18, 18, 22, 238))
    draw.rectangle([60, 38, 94, 61], fill=(18, 18, 22, 238))
    draw.line([14, 45, 98, 45], fill=(20, 20, 24, 245), width=3)
    return out


def embed_face(sess, crop112: Image.Image, bgr: bool) -> np.ndarray:
    arr = (np.asarray(crop112, dtype=np.float32) - 127.5) / 127.5
    if bgr:
        arr = arr[:, :, ::-1]
    pair = np.stack([arr, arr[:, ::-1]], axis=0).transpose(0, 3, 1, 2).astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(pair)})[0]
    return unit(unit(out[0]) + unit(out[1])).astype(np.float32)


def part_b_adaface_consensus():
    print("\n==> PART B: GlintR100 FP16 vs AdaFace IR-50 vs Dual-Model Consensus (LFW Hard Regimes)", flush=True)
    scrfd = make_session(SCRFD_PATH, 4)
    glint = make_session(GLINT_PATH, 4)
    ada = make_session(ADAFACE_PATH, 4)

    lines = LFW_PAIRS.read_text().splitlines()[1:401]
    pos_p, neg_p = [], []
    for ln in lines:
        parts = ln.split("\t")
        if len(parts) == 3 and len(pos_p) < 160:
            pos_p.append((parts[0], int(parts[1]), parts[0], int(parts[2])))
        elif len(parts) == 4 and len(neg_p) < 160:
            neg_p.append((parts[0], int(parts[1]), parts[2], int(parts[3])))

    needed = set()
    for a, ia, b, ib in pos_p + neg_p:
        needed.add(f"lfw/{a}/{a}_{ia:04d}.jpg")
        needed.add(f"lfw/{b}/{b}_{ib:04d}.jpg")

    aligned = {}
    with tarfile.open(LFW_TGZ, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name in needed:
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                c112 = scrfd_align_and_warp(scrfd, im)
                if c112 is not None:
                    aligned[m.name] = c112

    valid_pairs = []
    for label, plist in [(1, pos_p), (0, neg_p)]:
        for a, ia, b, ib in plist:
            ka, kb = f"lfw/{a}/{a}_{ia:04d}.jpg", f"lfw/{b}/{b}_{ib:04d}.jpg"
            if ka in aligned and kb in aligned:
                valid_pairs.append((label, ka, kb))

    labels = np.array([v[0] for v in valid_pairs])
    # Precompute clean references
    g_ref, a_ref = {}, {}
    for _, ka, kb in valid_pairs:
        if ka not in g_ref:
            g_ref[ka] = embed_face(glint, aligned[ka], bgr=False)
            a_ref[ka] = embed_face(ada, aligned[ka], bgr=True)
        if kb not in g_ref:
            g_ref[kb] = embed_face(glint, aligned[kb], bgr=False)
            a_ref[kb] = embed_face(ada, aligned[kb], bgr=True)

    for reg, fn in [
        ("Clean (112px)", lambda im: im),
        ("Low-Res (24px)", lambda im: im.resize((24, 24), Image.Resampling.BILINEAR).resize((112, 112), Image.Resampling.BILINEAR)),
        ("Tiny (16px)", lambda im: im.resize((16, 16), Image.Resampling.BILINEAR).resize((112, 112), Image.Resampling.BILINEAR)),
        ("Sunglasses", add_sunglasses),
    ]:
        gs, as_, cs = [], [], []
        for _, ka, kb in valid_pairs:
            deg = fn(aligned[kb])
            gq = embed_face(glint, deg, bgr=False)
            aq = embed_face(ada, deg, bgr=True)
            sv_g = float(g_ref[ka] @ gq)
            sv_a = float(a_ref[ka] @ aq)
            gs.append(sv_g)
            as_.append(sv_a)
            cs.append(0.55 * sv_g + 0.45 * sv_a)
        for mname, arr in [("GlintR100", gs), ("AdaFace IR50", as_), ("Consensus (0.55G+0.45A)", cs)]:
            v = np.array(arr)
            pos, neg = v[labels == 1], v[labels == 0]
            max_neg = float(neg.max())
            p99 = float(np.quantile(neg, 0.99))
            tar0 = float((pos > max_neg).mean())
            tar1 = float((pos >= p99).mean())
            print(f"  [{reg:15s} | {mname:21s}] maxNeg={max_neg:.3f} | TAR@0%FAR={tar0*100:5.1f}% | TAR@1%={tar1*100:5.1f}% | posMed={np.median(pos):.3f}", flush=True)


def part_c_cluster_alpha_qe():
    """Tests online greedy + graph merge vs + alpha-QE face-level refinement on degraded LFW identities."""
    print("\n==> PART C: Face-Level Alpha-QE Re-Clustering (Adversarial Order + Degraded LFW)", flush=True)
    # Build 25 people x 6 clean + 2 degraded (24px / sunglasses) = 200 faces using aligned crops
    scrfd = make_session(SCRFD_PATH, 4)
    glint = make_session(GLINT_PATH, 4)
    by_person = defaultdict(list)
    with tarfile.open(LFW_TGZ, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".jpg"):
                continue
            parts = m.name.split("/")
            if len(parts) == 3:
                by_person[parts[1]].append(m)
        peeps = sorted([p for p, ms in by_person.items() if len(ms) >= 8])[:25]
        vecs, gt_ids, qualities = [], [], []
        rng = random.Random(2026)
        for pid_idx, p in enumerate(peeps):
            ms = by_person[p][:8]
            for k, m in enumerate(ms):
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                c112 = scrfd_align_and_warp(scrfd, im)
                if c112 is None:
                    continue
                q = 0.85
                if k == 6:
                    c112 = c112.resize((20, 20), Image.Resampling.BILINEAR).resize((112, 112), Image.Resampling.BILINEAR)
                    q = 0.42
                elif k == 7:
                    c112 = add_sunglasses(c112)
                    q = 0.48
                vecs.append(embed_face(glint, c112, bgr=False))
                gt_ids.append(pid_idx)
                qualities.append(q)

    # Adversarial order: degraded faces first, high-quality faces later
    order = sorted(range(len(vecs)), key=lambda i: (qualities[i], rng.random()))
    vecs = np.array(vecs)[order]
    gt_ids = np.array(gt_ids)[order]
    qualities = np.array(qualities)[order]

    # Greedy online clustering matching Lumina live thresholds (0.45 cluster, 0.47 singleton)
    clusters = []  # list of list of face idx
    for idx in range(len(vecs)):
        v = vecs[idx]
        best_c, best_s = -1, -1.0
        for ci, members in enumerate(clusters):
            cen = unit(vecs[members].mean(axis=0))
            s = max(float(v @ cen), float((vecs[members] @ v).max()))
            th = 0.47 if len(members) <= 1 else 0.45
            if s >= th and s > best_s:
                best_s, best_c = s, ci
        if best_c >= 0:
            clusters[best_c].append(idx)
        else:
            clusters.append([idx])

    def b3_metrics(cl_list, name):
        f_to_c = {}
        for ci, mems in enumerate(cl_list):
            for f in mems:
                f_to_c[f] = ci
        gt_groups = defaultdict(set)
        for i, g in enumerate(gt_ids):
            gt_groups[g].add(i)
        pr_sum, rc_sum, n = 0.0, 0.0, len(vecs)
        wrong_pairs = 0
        for ci, mems in enumerate(cl_list):
            for a in range(len(mems)):
                for b in range(a + 1, len(mems)):
                    if gt_ids[mems[a]] != gt_ids[mems[b]]:
                        wrong_pairs += 1
        for i in range(n):
            cset = set(cl_list[f_to_c[i]])
            gset = gt_groups[gt_ids[i]]
            inter = len(cset & gset)
            pr_sum += inter / len(cset)
            rc_sum += inter / len(gset)
        p, r = pr_sum / n, rc_sum / n
        f1 = 2 * p * r / (p + r)
        print(f"  [{name:34s}] clusters={len(cl_list):2d} (true=25) | B3 P={p*100:5.1f}% R={r*100:5.1f}% F1={f1*100:5.2f}% | wrong_pairs={wrong_pairs}", flush=True)

    b3_metrics(clusters, "BEFORE (Greedy + Online)")

    # Graph consolidation (0.475 / 0.495 / 0.535 mutual best)
    changed = True
    while changed:
        changed = False
        m_cens = [unit(vecs[m].mean(axis=0)) for m in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = float(m_cens[i] @ m_cens[j])
                th = 0.475 if (len(clusters[i]) >= 2 and len(clusters[j]) >= 2) else (0.495 if max(len(clusters[i]), len(clusters[j])) >= 2 else 0.535)
                if s >= th:
                    clusters[i].extend(clusters[j])
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break
    b3_metrics(clusters, "+ Cluster Graph Consolidation")

    # Face-level alpha-QE (alpha=2.0) re-assignment of small unconfirmed clusters (<=2) into >=3 clusters
    anchors = [c for c in clusters if len(c) >= 3]
    small = [c for c in clusters if len(c) < 3]
    anchor_qe = []
    for c in anchors:
        cen = unit(vecs[c].mean(axis=0))
        sims = np.clip(vecs[c] @ cen, 0.0, 1.0)
        w = (sims ** 2.0)[:, None] * qualities[c, None]
        anchor_qe.append(unit((vecs[c] * w).sum(axis=0)))

    kept_small = []
    for sc in small:
        leftover = []
        for f in sc:
            v = vecs[f]
            sims = [float(v @ aq) for aq in anchor_qe]
            best_i = int(np.argmax(sims))
            second_s = sorted(sims, reverse=True)[1] if len(sims) > 1 else -1.0
            max_proto = float((vecs[anchors[best_i]] @ v).max())
            # Match either strong alpha-QE core (>= 0.40) OR strong prototype (>= 0.43) with margin >= 0.05
            if (sims[best_i] >= 0.40 or max_proto >= 0.43) and (sims[best_i] - second_s >= 0.05):
                anchors[best_i].append(f)
            else:
                leftover.append(f)
        if leftover:
            kept_small.append(leftover)
    b3_metrics(anchors + kept_small, "AFTER (+ Face-Level Alpha-QE)")


if __name__ == "__main__":
    part_a_body_reid()
    part_b_adaface_consensus()
    part_c_cluster_alpha_qe()
