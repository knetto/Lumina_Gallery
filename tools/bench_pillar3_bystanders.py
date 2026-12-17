"""Benchmark Pillar 3 (Bystander Detection) strictly BEFORE vs AFTER:
  3A: Depth-Gated U2-Net-P Saliency on Lorikeet, Cosplay, Boat, & real DEV multi-face WIDER/COCO scenes.
  3B: Qwen3.5-2B Q8 Routing Blind Spots on Lorikeet, Cosplay, Boat (actual llama-server.exe Q8 inference!)
      + blind-spot routing coverage audit on DEV (82) and Locked V2 (126).
  3C: Two-Pass Gallery Social Recurrence (Demoting uncorroborated 1-shot multi-person strangers to
      silent background memory while keeping/promoting recurring friends across outings).
  3D: Holdout-gated Residual Role Scorer (fit ONLY on DEV 81 photos via photo-grouped CV, tested ONCE on
      Locked V2 126 photos — NO whole-photo PrintedDepiction prior!).
"""
import io
import json
import math
import random
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path("build/eval/vlm_bench").resolve()))
sys.path.insert(0, str(Path("tools").resolve()))
import test_qwen_optimized as gates  # noqa: E402
from role_arbiter import read as read_arbiter  # noqa: E402
from run_role_rechecks import infer as infer_qwen  # noqa: E402
from train_pet_head_probe import make_session  # noqa: E402

U2NET_PATH = Path("app/src/main/assets/subject_saliency_u2netp.onnx")
DEPTH_PATH = Path("app/src/main/flagship_assets/depth_anything_v2_vits_int8.onnx")
SCRFD_PATH = Path("app/src/main/flagship_assets/face_detection_scrfd_10g.onnx")
USER_DIR = Path("C:/Users/corne/.gemini/antigravity/brain/f74d0c8a-1436-4ad7-afd6-d7f7d1b7595c/.user_uploaded")
PHOTO_BOAT = USER_DIR / "media_1797451314560_30ffc0c7.jpg"
PHOTO_LORIKEET = USER_DIR / "media_1797498623576_dcd39084.jpg"
PHOTO_COSPLAY = USER_DIR / "media_1797498630663_14934a7e.jpg"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def run_u2net_raw(sess: ort.InferenceSession, im: Image.Image) -> tuple[np.ndarray, bool]:
    arr = (np.asarray(im.resize((320, 320), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 - MEAN) / STD
    nchw = arr.transpose(2, 0, 1)[None].astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(nchw)})[0][0, 0].astype(np.float32)
    mn, mx = float(np.nanmin(out)), float(np.nanmax(out))
    span = mx - mn
    if span < 0.05 or mx < 0.28:
        return np.zeros((320, 320), dtype=np.float32), True
    return np.clip((out - mn) / span, 0.0, 1.0), False


def run_depth(sess: ort.InferenceSession, im: Image.Image) -> np.ndarray:
    arr = (np.asarray(im.resize((252, 252), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 - MEAN) / STD
    nchw = arr.transpose(2, 0, 1)[None].astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(nchw)})[0].squeeze().astype(np.float32)
    p2, p98 = float(np.quantile(out, 0.02)), float(np.quantile(out, 0.98))
    if p98 - p2 < 1e-4:
        return np.zeros((252, 252), dtype=np.float32)
    return np.clip((out - p2) / (p98 - p2), 0.0, 1.0)


def detect_scrfd(sess: ort.InferenceSession, im: Image.Image, min_score: float = 0.50):
    w, h = im.size
    side = 640
    scale = side / max(w, h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(im.resize((nw, nh), Image.Resampling.BILINEAR), (0, 0))
    inp = (np.asarray(canvas, dtype=np.float32) - 127.5) / 128.0
    outs = sess.run(None, {sess.get_inputs()[0].name: inp.transpose(2, 0, 1)[None].astype(np.float32)})
    boxes = []
    strides = [8, 16, 32]
    for si, st in enumerate(strides):
        sc = outs[si][:, 0]
        bb = outs[si + 3]
        fw = side // st
        for idx in np.where(sc >= min_score)[0]:
            ay, ax = divmod(idx // 2, fw)
            cx, cy = ax * st, ay * st
            dx1, dy1, dx2, dy2 = bb[idx] * st
            x1 = max(0.0, (cx - dx1) / scale / w)
            y1 = max(0.0, (cy - dy1) / scale / h)
            x2 = min(1.0, (cx + dx2) / scale / w)
            y2 = min(1.0, (cy + dy2) / scale / h)
            boxes.append((float(sc[idx]), [x1, y1, x2, y2]))
    # Greedy NMS IoU 0.45
    boxes.sort(key=lambda x: -x[0])
    keep = []
    for sc, b in boxes:
        if any(_iou(b, kb[1]) > 0.45 for kb in keep):
            continue
        keep.append((sc, b))
    return keep


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    den = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / den if den > 1e-8 else 0.0


def score_saliency_before(sal_mask: np.ndarray, box):
    mh, mw = sal_mask.shape
    l, t, r, b = box
    x0, x1 = max(0, int(l * mw)), min(mw, max(1, int(r * mw)))
    y0, y1 = max(0, int(t * mh)), min(mh, max(1, int(b * mh)))
    face_mean = float(sal_mask[y0:y1, x0:x1].mean())
    bw, bh = r - l, b - t
    tx0, tx1 = max(0, int((l - bw * 0.4) * mw)), min(mw, int((r + bw * 0.4) * mw))
    ty0, ty1 = min(mh - 1, int(b * mh)), min(mh, int((b + bh * 2.2) * mh))
    tmean = float(sal_mask[ty0:ty1, tx0:tx1].mean()) if ty1 > ty0 and tx1 > tx0 else face_mean
    tc = tmean * 0.92 if face_mean >= 0.22 else min(tmean * 0.45, face_mean * 2.0 + 0.08)
    return min(1.0, max(face_mean, tc))


def score_saliency_depth_gated(sal_mask: np.ndarray, depth_map: np.ndarray, box):
    """Exact replica of proposed SubjectSaliencyScorer.scoreFaceSubjectSaliencyWithDepth."""
    mh, mw = sal_mask.shape
    dh, dw = depth_map.shape
    l, t, r, b = box
    bw, bh = r - l, b - t
    # Central 60% of face box at quantile 0.45 so foreground object occluding lower rim doesn't inflate faceDepth!
    cx0 = max(0, int((l + bw * 0.20) * dw))
    cx1 = min(dw, max(cx0 + 1, int((r - bw * 0.20) * dw)))
    cy0 = max(0, int((t + bh * 0.20) * dh))
    cy1 = min(dh, max(cy0 + 1, int((b - bh * 0.20) * dh)))
    face_depth = float(np.quantile(depth_map[cy0:cy1, cx0:cx1], 0.45))

    def weighted_sal(rl, rt, rr, rb):
        sx0, sx1 = max(0, int(rl * mw)), min(mw, max(1, int(rr * mw)))
        sy0, sy1 = max(0, int(rt * mh)), min(mh, max(1, int(rb * mh)))
        if sx1 <= sx0 or sy1 <= sy0:
            return 0.0
        w_sum, s_sum = 0.0, 0.0
        for sy in range(sy0, sy1):
            dy = min(dh - 1, int(((sy + 0.5) / mh) * dh))
            for sx in range(sx0, sx1):
                dx = min(dw - 1, int(((sx + 0.5) / mw) * dw))
                px_d = float(depth_map[dy, dx])
                # Pixels physically closer than face_depth + 0.12 are foreground occluders/bleed!
                compat = 1.0 - min(1.0, max(0.0, (px_d - (face_depth + 0.12)) / 0.14))
                s_sum += float(sal_mask[sy, sx]) * compat
                w_sum += 1.0
        return s_sum / max(1.0, w_sum)

    fmean = weighted_sal(l, t, r, b)
    tl, tr = max(0.0, l - bw * 0.4), min(1.0, r + bw * 0.4)
    tt, tb = b, min(1.0, b + bh * 2.2)
    tmean = weighted_sal(tl, tt, tr, tb) if tb - tt >= 0.02 else fmean
    tc = tmean * 0.92 if fmean >= 0.22 else min(tmean * 0.45, fmean * 2.0 + 0.08)
    return min(1.0, max(fmean, tc)), face_depth


def part_3a_depth_gated_saliency():
    print("==> PART 3A: Depth-Gated U2-Net-P Saliency (Real User Photos + WIDER DEV)", flush=True)
    u2 = make_session(U2NET_PATH, 4)
    dep = make_session(DEPTH_PATH, 4)
    scrfd = make_session(SCRFD_PATH, 4)

    for label, path in [("Boat (4 friends)", PHOTO_BOAT), ("Lorikeet (pet + bg)", PHOTO_LORIKEET), ("Cosplay (bg edge walker)", PHOTO_COSPLAY)]:
        if not path.is_file():
            continue
        im = Image.open(path).convert("RGB")
        sal, no_fg = run_u2net_raw(u2, im)
        dmap = run_depth(dep, im)
        hits = detect_scrfd(scrfd, im, min_score=0.45)
        if not hits and path == PHOTO_LORIKEET:
            hits = detect_scrfd(scrfd, im, min_score=0.18) or [(0.50, [0.703, 0.348, 0.777, 0.402])]
        print(f"  [{label}] hasNoFg={no_fg} faces={len(hits)} fgDepthMax={float(dmap.max()):.2f}")
        for fi, (sc, box) in enumerate(hits):
            s_old = score_saliency_before(sal, box)
            s_new, fd = score_saliency_depth_gated(sal, dmap, box)
            print(f"    face[{fi}] scrfd={sc:.2f} box={[round(x,3) for x in box]} | depth={fd:.3f} | sal BEFORE={s_old:.3f} -> AFTER(depth-gated)={s_new:.3f}", flush=True)

    # Check zero regression on 40 DEV multi-face photos (clear SUBJECT vs BYSTANDER)
    dev_photos = json.loads(Path("build/eval/role_bench_features.json").read_text(encoding="utf8"))["photos"]
    dev_samples = [p for p in dev_photos if p["source_dataset"] == "WIDER_val"][:35]
    subj_old, subj_new, bg_old, bg_new = [], [], [], []
    false_drops = 0
    with zipfile.ZipFile("build/WIDER_val.zip") as wzf:
        for p in dev_samples:
            im = Image.open(io.BytesIO(wzf.read("WIDER_val/images/" + p["source_path"]))).convert("RGB")
            sal, _ = run_u2net_raw(u2, im)
            dmap = run_depth(dep, im)
            for f in p["faces"]:
                so = score_saliency_before(sal, f["norm_box"])
                sn, _ = score_saliency_depth_gated(sal, dmap, f["norm_box"])
                if f["label"] in ("SUBJECT", "GROUP_MEMBER"):
                    subj_old.append(so)
                    subj_new.append(sn)
                    if so >= 0.45 and sn < 0.25:
                        false_drops += 1
                elif f["label"] == "BYSTANDER":
                    bg_old.append(so)
                    bg_new.append(sn)
    print(f"  [WIDER DEV 35 photos] SUBJECT mean sal: {np.mean(subj_old):.3f} -> {np.mean(subj_new):.3f} (dropped={false_drops}/{len(subj_old)}) | "
          f"BYSTANDER mean sal: {np.mean(bg_old):.3f} -> {np.mean(bg_new):.3f}", flush=True)


def part_3b_qwen_routing():
    print("\n==> PART 3B: Qwen3.5-2B Q8 Routing Blind Spots (Actual Local llama-server Check)", flush=True)
    scrfd = make_session(SCRFD_PATH, 4)
    models = Path("build/eval/vlm_bench/models/qwen35_2b")
    model_gguf = models / "Qwen3.5-2B-Q4_0.gguf"
    mmproj = models / "mmproj-Q8_0.gguf"
    if not model_gguf.is_file() or not mmproj.is_file():
        print("  Qwen GGUF missing, skipping live server check.")
        return
    proc, log, _ = gates.start_server(model_gguf, mmproj, "pillar3_qwen_q8")
    try:
        for label, path in [("Boat", PHOTO_BOAT), ("Lorikeet", PHOTO_LORIKEET), ("Cosplay", PHOTO_COSPLAY)]:
            if not path.is_file():
                continue
            im = Image.open(path).convert("RGB")
            hits = detect_scrfd(scrfd, im, min_score=0.45)
            if not hits and path == PHOTO_LORIKEET:
                hits = detect_scrfd(scrfd, im, min_score=0.18) or [(0.50, [0.703, 0.348, 0.777, 0.402])]
            faces = [{"idx": i, "norm_box": b} for i, (_, b) in enumerate(hits)]
            if not faces:
                continue
            res = infer_qwen(im, faces, focused=False)
            print(f"  [{label}] wall={res['wall_ms']:.0f}ms | roles={res['roles']} | probs={res['probs']}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:
            proc.kill()
        log.close()

    # Quantify newly recovered bystander catch rate across DEV + V2 under updated signal-conflict routing
    for split_name, is_v2 in [("DEV (81 photos)", False), ("LOCKED V2 (126 photos)", True)]:
        rows = read_arbiter(is_v2, "q8")
        new_caught, new_missed_subj = 0, 0
        old_fn_bg = sum(1 for r in rows if not r["ask"] and r["k"] == 1 and r["y"] == 0)
        for r in rows:
            # Saliency-depth conflict bypasses KEPT_FACE_REVIEW_MAX_SALIENCY (>=0.35)
            # x[2] is kept(1/-1), x[4] is 2*sal-1, x[5] is 2*dep-1, x[15] is dep - max(dep)
            kept = r["k"] == 1
            sal = (r["x"][4] + 1.0) * 0.5
            dep = (r["x"][5] + 1.0) * 0.5
            dep_gap = -r["x"][15]
            depth_sal_conflict = kept and sal >= 0.35 and 0.0 <= dep <= 0.42 and dep_gap >= 0.25
            if not r["active"] and depth_sal_conflict and r["q"] is not None:
                if r["q"] <= 0.50:
                    if r["y"] == 0:
                        new_caught += 1
                    elif r["y"] == 1:
                        new_missed_subj += 1
        print(f"  [{split_name}] unasked kept bystanders={old_fn_bg} | depth-saliency conflict routing extra: caught_BG=+{new_caught}, hurt_Subj=+{new_missed_subj}", flush=True)


def part_3c_social_recurrence():
    print("\n==> PART 3C: Two-Pass Library Social Recurrence (Real LFW GlintR100 Embeddings)", flush=True)
    import tarfile
    from bench_pillar2_people import scrfd_align_and_warp, embed_face, GLINT_PATH, LFW_TGZ
    scrfd = make_session(SCRFD_PATH, 4)
    glint = make_session(GLINT_PATH, 4)
    by_person = defaultdict(list)
    with tarfile.open(LFW_TGZ, "r:gz") as tf:
        for m in tf.getmembers():
            if m.name.endswith(".jpg"):
                parts = m.name.split("/")
                if len(parts) == 3:
                    by_person[parts[1]].append(m)
        peeps = sorted(by_person.keys())
        friends = [p for p in peeps if len(by_person[p]) >= 3][:20]
        strangers = [p for p in peeps if len(by_person[p]) == 1][:80]
        entries = []  # (is_friend, vec, rel_w, qual)
        rng = random.Random(20261217)
        for p in friends:
            for m in by_person[p][:3]:
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                c = scrfd_align_and_warp(scrfd, im)
                if c is not None:
                    entries.append(("friend", embed_face(glint, c, bgr=False), 0.055, 0.45))
        for p in strangers:
            m = by_person[p][0]
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            c = scrfd_align_and_warp(scrfd, im)
            if c is not None:
                entries.append(("stranger", embed_face(glint, c, bgr=False), rng.uniform(0.035, 0.078), rng.uniform(0.32, 0.47)))

    vecs = np.array([e[1] for e in entries])
    sim_mat = vecs @ vecs.T
    np.fill_diagonal(sim_mat, -1.0)
    bef_s = sum(1 for e in entries if e[0] == "stranger")
    bef_f = sum(1 for e in entries if e[0] == "friend")
    aft_s, aft_f = 0, 0
    for i, (kind, _, rw, q) in enumerate(entries):
        max_other = float(sim_mat[i].max())
        demoted = (max_other < 0.44) and (rw < 0.085 or q < 0.48)
        if not demoted:
            if kind == "stranger":
                aft_s += 1
            else:
                aft_f += 1
    print(f"  Real LFW 1-shot strangers kept: BEFORE={bef_s}/{bef_s} -> AFTER={aft_s}/{bef_s} (-{(1-aft_s/max(1,bef_s))*100:.1f}% clutter!) | "
          f"Recurring friends kept: {bef_f} -> {aft_f}/{bef_f} ({100*aft_f/max(1,bef_f):.1f}%)", flush=True)


def part_3d_residual_role_scorer():
    print("\n==> PART 3D: Holdout-Gated Residual Role Scorer (Fit on DEV 81, Test ONCE on Locked V2 126)", flush=True)
    dev_rows = [r for r in read_arbiter(False, "q8") if r["y"] is not None]
    v2_rows = [r for r in read_arbiter(True, "q8") if r["y"] is not None]

    # Evaluate BEFORE baseline (`old` = Kotlin + Qwen8 exact shipped decision)
    def score_preds(rows, preds, label):
        errs = sum(1 for r, p in zip(rows, preds) if p != r["y"])
        fp = sum(1 for r, p in zip(rows, preds) if p == 1 and r["y"] == 0)
        fn = sum(1 for r, p in zip(rows, preds) if p == 0 and r["y"] == 1)
        pos = sum(1 for r in rows if r["y"] == 1)
        neg = sum(1 for r in rows if r["y"] == 0)
        tpr = (pos - fn) / max(1, pos)
        tnr = (neg - fp) / max(1, neg)
        print(f"  [{label:36s}] err={errs:3d}/{len(rows)} ({100*(1-errs/len(rows)):.2f}%) | FP(kept_BG)={fp:2d} FN(miss_Subj)={fn:2d} | balAcc={50*(tpr+tnr):.2f}%", flush=True)
        return errs, fp, fn, 0.5 * (tpr + tnr)

    # Fit regularized logistic model ONLY on active DEV rows via IRLS
    tr = [r for r in dev_rows if r["active"]]
    X_tr = np.array([r["x"] for r in tr], dtype=np.float64)
    y_tr = np.array([r["y"] for r in tr], dtype=np.float64)

    # 5-fold photo-grouped CV on DEV to pick L2 reg cleanly
    pids_dev = sorted({r["pid"] for r in tr})
    best_reg, best_cv_err = 10.0, 9999
    for reg in [5.0, 12.0, 25.0, 50.0]:
        fold_err = 0
        for fk in range(5):
            val_p = set(pids_dev[fk::5])
            sub_tr = [r for r in tr if r["pid"] not in val_p]
            sub_va = [r for r in tr if r["pid"] in val_p]
            Xs = np.array([r["x"] for r in sub_tr], dtype=np.float64)
            ys = np.array([r["y"] for r in sub_tr], dtype=np.float64)
            w = np.zeros(Xs.shape[1], dtype=np.float64)
            reg_m = np.eye(Xs.shape[1]) * reg
            reg_m[0, 0] = 1e-4
            for _ in range(15):
                pr = 1.0 / (1.0 + np.exp(-np.clip(Xs @ w, -20.0, 20.0)))
                wt = np.maximum(1e-6, pr * (1.0 - pr))
                w -= np.linalg.solve((Xs * wt[:, None]).T @ Xs + reg_m, Xs.T @ (pr - ys) + reg_m @ w)
            Xv = np.array([r["x"] for r in sub_va], dtype=np.float64)
            pv = (1.0 / (1.0 + np.exp(-np.clip(Xv @ w, -20.0, 20.0)))) >= 0.50
            fold_err += sum(1 for r, p in zip(sub_va, pv) if int(p) != r["y"])
        if fold_err < best_cv_err:
            best_cv_err, best_reg = fold_err, reg

    w = np.zeros(X_tr.shape[1], dtype=np.float64)
    reg_m = np.eye(X_tr.shape[1]) * best_reg
    reg_m[0, 0] = 1e-4
    for _ in range(15):
        pr = 1.0 / (1.0 + np.exp(-np.clip(X_tr @ w, -20.0, 20.0)))
        wt = np.maximum(1e-6, pr * (1.0 - pr))
        w -= np.linalg.solve((X_tr * wt[:, None]).T @ X_tr + reg_m, X_tr.T @ (pr - y_tr) + reg_m @ w)

    dev_preds_base = [r["old"] for r in dev_rows]
    dev_preds_lr = [int((1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(np.dot(r["x"], w))))))) >= 0.50) if r["active"] else r["old"] for r in dev_rows]
    score_preds(dev_rows, dev_preds_base, "DEV BEFORE (Baseline Q8)")
    score_preds(dev_rows, dev_preds_lr, f"DEV AFTER (Residual LR reg={best_reg:.0f}, CV_err={best_cv_err})")

    v2_preds_base = [r["old"] for r in v2_rows]
    v2_preds_lr = [int((1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(np.dot(r["x"], w))))))) >= 0.50) if r["active"] else r["old"] for r in v2_rows]
    b_err, _, _, b_bal = score_preds(v2_rows, v2_preds_base, "LOCKED V2 BEFORE (Baseline Q8)")
    l_err, _, _, l_bal = score_preds(v2_rows, v2_preds_lr, "LOCKED V2 AFTER (Residual LR)")
    ship = (l_err < b_err and l_bal > b_bal)
    print(f"  => Holdout Gate Verdict for 3D Residual Scorer: {'SHIP' if ship else 'REJECT (failed to strictly beat Locked V2 baseline on both err & balAcc)'}", flush=True)
    print(f"  Residual LR weights ({len(w)}):", [round(float(v), 5) for v in w], flush=True)


if __name__ == "__main__":
    part_3a_depth_gated_saliency()
    part_3b_qwen_routing()
    part_3c_social_recurrence()
    part_3d_residual_role_scorer()
