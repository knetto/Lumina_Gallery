"""Empirical holdout benchmarks for the Final Recognition Polish:
  Part 1: People — AdaFace + DVT1 Global Consolidation & Merge Prompt Filtering (LFW 25x8 adversarial + degraded)
  Part 2: Pets   — Same-Breed Lookalike Disambiguation & Dual-Head Consolidation (Oxford VAL Cats & Dogs)
  Part 3: Bystanders — Holdout-Gated Interaction LR / 2-Layer MLP / Depth-2 GBDT vs 17-Weight Linear Arbiter
                       (fit/CV strictly on DEV 81, tested ONCE on LOCKED V2 126 + Hotel Steps)
                       + Gallery Prior & User Calibration Shift check.
"""
import io
import math
import random
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

import bench_pillar2_people as p2
from bench_pillar1_pets import (
    DINO_PATH,
    MEGA_PATH,
    OUT_PROBE,
    extract_dual_embeddings,
)
from role_arbiter import read as read_arbiter
from train_pet_head_probe import build_body_crop, load_oxford_labeled_samples, make_session

W_SHIPPED = np.array([
    -0.57578, 1.65437, 0.48525, 0.85355, 0.53684, 0.15625,
    -0.34682, -0.73734, -0.01669, 0.07561, 0.13687, 0.22149,
    0.26670, 0.24425, -0.41875, -0.27802, 0.07416,
], dtype=np.float64)


def unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(1e-8, n)


def part1_people_adaface_consolidation():
    print("==> PART 1: People — AdaFace Global Consolidation & Merge Prompt Filtering (LFW 25x8)", flush=True)
    scrfd = make_session(p2.SCRFD_PATH, 4)
    glint = make_session(p2.GLINT_PATH, 4)
    ada = make_session(p2.ADAFACE_PATH, 4)

    by_person = defaultdict(list)
    with tarfile.open(p2.LFW_TGZ, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".jpg"):
                continue
            parts = m.name.split("/")
            if len(parts) == 3:
                by_person[parts[1]].append(m)
        peeps = sorted([p for p, ms in by_person.items() if len(ms) >= 8])[:45]
        g_vecs, a_vecs, gt_ids, qualities = [], [], [], []
        rng = random.Random(2026)
        for pid_idx, p in enumerate(peeps):
            for k, m in enumerate(by_person[p][:8]):
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                c112 = p2.scrfd_align_and_warp(scrfd, im)
                if c112 is None:
                    continue
                q = 0.85
                if k == 6:
                    c112 = c112.resize((20, 20), Image.Resampling.BILINEAR).resize((112, 112), Image.Resampling.BILINEAR)
                    q = 0.42
                elif k == 7:
                    c112 = p2.add_sunglasses(c112)
                    q = 0.48
                g_vecs.append(p2.embed_face(glint, c112, bgr=False))
                a_vecs.append(p2.embed_face(ada, c112, bgr=True))
                gt_ids.append(pid_idx)
                qualities.append(q)

    order = sorted(range(len(g_vecs)), key=lambda i: (qualities[i], rng.random()))
    g_vecs = np.array(g_vecs)[order]
    a_vecs = np.array(a_vecs)[order]
    gt_ids = np.array(gt_ids)[order]
    qualities = np.array(qualities)[order]

    # Online greedy matching (0.47 singleton / 0.45 cluster)
    clusters = []
    for idx in range(len(g_vecs)):
        v = g_vecs[idx]
        best_c, best_s = -1, -1.0
        for ci, mems in enumerate(clusters):
            cen = unit(g_vecs[mems].mean(axis=0))
            s = max(float(v @ cen), float((g_vecs[mems] @ v).max()))
            th = 0.47 if len(mems) <= 1 else 0.45
            if s >= th and s > best_s:
                best_s, best_c = s, ci
        if best_c >= 0:
            clusters[best_c].append(idx)
        else:
            clusters.append([idx])

    def eval_b3(cl_list, tag):
        f2c = {f: ci for ci, mems in enumerate(cl_list) for f in mems}
        gt_g = defaultdict(set)
        for i, g in enumerate(gt_ids):
            gt_g[g].add(i)
        pr, rc, n = 0.0, 0.0, len(g_vecs)
        wrong_pairs = 0
        for mems in cl_list:
            for a in range(len(mems)):
                for b in range(a + 1, len(mems)):
                    if gt_ids[mems[a]] != gt_ids[mems[b]]:
                        wrong_pairs += 1
        for i in range(n):
            cset = set(cl_list[f2c[i]])
            gset = gt_g[gt_ids[i]]
            inter = len(cset & gset)
            pr += inter / len(cset)
            rc += inter / len(gset)
        p, r = pr / n, rc / n
        f1 = 2 * p * r / (p + r)
        print(f"  [{tag:40s}] clusters={len(cl_list):2d} | P={p*100:5.1f}% R={r*100:5.1f}% F1={f1*100:5.2f}% | wrong_pairs={wrong_pairs}", flush=True)
        return len(cl_list), p, r, f1, wrong_pairs

    # Graph Consolidation (0.475 / 0.495 / 0.535)
    changed = True
    while changed:
        changed = False
        cens = [unit(g_vecs[m].mean(axis=0)) for m in clusters]
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                th = 0.475 if (len(clusters[i]) >= 2 and len(clusters[j]) >= 2) else (0.495 if max(len(clusters[i]), len(clusters[j])) >= 2 else 0.535)
                if float(cens[i] @ cens[j]) >= th:
                    clusters[i].extend(clusters[j])
                    clusters.pop(j)
                    changed = True
                    break
            if changed:
                break

    # Face-level alpha-QE (alpha=2.0)
    anchors = [c for c in clusters if len(c) >= 3]
    small = [c for c in clusters if len(c) < 3]
    aqe = []
    for c in anchors:
        cen = unit(g_vecs[c].mean(axis=0))
        sims = np.clip(g_vecs[c] @ cen, 0.0, 1.0)
        w = (sims ** 2.0)[:, None] * qualities[c, None]
        aqe.append(unit((g_vecs[c] * w).sum(axis=0)))
    kept_small = []
    for sc in small:
        leftover = []
        for f in sc:
            v = g_vecs[f]
            sims = [float(v @ aq) for aq in aqe]
            bi = int(np.argmax(sims))
            sec = sorted(sims, reverse=True)[1] if len(sims) > 1 else -1.0
            mp = float((g_vecs[anchors[bi]] @ v).max())
            if (sims[bi] >= 0.40 or mp >= 0.43) and (sims[bi] - sec >= 0.05):
                anchors[bi].append(f)
            else:
                leftover.append(f)
        if leftover:
            kept_small.append(leftover)
    cur = anchors + kept_small
    eval_b3(cur, "BEFORE (+Graph + alpha-QE)")

    # Evaluate AdaFace global consolidation on remaining split pairs across thresholds
    for g_min, a_min, c_min, lbl in [
        (0.405, 0.500, 0.475, "Strict  g>=0.405 a>=0.50 c>=0.475"),
        (0.380, 0.490, 0.460, "Modest  g>=0.380 a>=0.49 c>=0.460"),
    ]:
        sim_cur = [list(c) for c in cur]
        ada_merges = 0
        while True:
            cens = [unit(g_vecs[m].mean(axis=0)) for m in sim_cur]
            cands = []
            for i in range(len(sim_cur)):
                for j in range(i + 1, len(sim_cur)):
                    if len(sim_cur[i]) < 2 and len(sim_cur[j]) < 2:
                        continue
                    edge_th = 0.475 if (len(sim_cur[i]) >= 2 and len(sim_cur[j]) >= 2) else 0.495
                    g_mat = g_vecs[sim_cur[i]] @ g_vecs[sim_cur[j]].T
                    glint_sim = max(float(cens[i] @ cens[j]), float(g_mat.max()))
                    if not (g_min <= glint_sim < edge_th):
                        continue
                    sec = -1.0
                    for k in range(len(sim_cur)):
                        if k in (i, j):
                            continue
                        s_ik = max(float(cens[i] @ cens[k]), float((g_vecs[sim_cur[i]] @ g_vecs[sim_cur[k]].T).max()))
                        s_jk = max(float(cens[j] @ cens[k]), float((g_vecs[sim_cur[j]] @ g_vecs[sim_cur[k]].T).max()))
                        sec = max(sec, s_ik, s_jk)
                    if glint_sim - sec < 0.085:
                        continue
                    cands.append((glint_sim, i, j))
            cands.sort(reverse=True)
            merged_any = False
            for glint_sim, i, j in cands:
                ti = sorted(sim_cur[i], key=lambda f: -qualities[f])[:3]
                sj = sorted(sim_cur[j], key=lambda f: -qualities[f])[:3]
                ada_sim = float((a_vecs[ti] @ a_vecs[sj].T).max())
                cons = 0.55 * glint_sim + 0.45 * ada_sim
                if ada_sim >= a_min and cons >= c_min:
                    sim_cur[i].extend(sim_cur[j])
                    sim_cur.pop(j)
                    ada_merges += 1
                    merged_any = True
                    break
            if not merged_any:
                break
        eval_b3(sim_cur, f"AFTER ({lbl}, m={ada_merges})")

    # Diagnostic on remaining same-identity splits vs impostor pairs
    cens = [unit(g_vecs[m].mean(axis=0)) for m in cur]
    true_all, imp_all = 0, 0
    true_kept, imp_vetoed = 0, 0
    true_boosted, imp_boosted = 0, 0
    for i in range(len(cur)):
        for j in range(i + 1, len(cur)):
            g_sim = max(float(cens[i] @ cens[j]), float((g_vecs[cur[i]] @ g_vecs[cur[j]].T).max()))
            if not (0.33 <= g_sim < 0.475):
                continue
            same_gt = len({gt_ids[f] for f in cur[i]} & {gt_ids[f] for f in cur[j]}) > 0
            ti = sorted(cur[i], key=lambda f: -qualities[f])[:3]
            sj = sorted(cur[j], key=lambda f: -qualities[f])[:3]
            a_sim = float((a_vecs[ti] @ a_vecs[sj].T).max())
            if same_gt:
                true_all += 1
                if a_sim >= 0.24:
                    true_kept += 1
                if a_sim >= 0.46:
                    true_boosted += 1
            else:
                imp_all += 1
                if a_sim < 0.24:
                    imp_vetoed += 1
                if a_sim >= 0.46:
                    imp_boosted += 1
    print(f"  [Merge Prompt Filter glint in [0.33,0.475)] true_splits={true_all} (kept@>=0.24={true_kept}, boosted@>=0.46={true_boosted}) | "
          f"impostor_pairs={imp_all} (vetoed@<0.24={imp_vetoed}, boosted={imp_boosted})", flush=True)


def part2_pets_same_breed_lookalikes():
    print("\n==> PART 2: Pets — Dual-Head Consolidation & Same-Breed Lookalike Disambiguation (Oxford VAL)", flush=True)
    records = load_oxford_labeled_samples(max_samples=2200, seed=20261217)
    val_recs = records[int(len(records) * 0.80):]
    probe_floats = np.fromfile(OUT_PROBE, dtype="<f4")
    w_probe, b_probe = probe_floats[:384], float(probe_floats[384])
    dino_sess = make_session(DINO_PATH, threads=4)
    mega_sess = make_session(MEGA_PATH, threads=4)
    rng = random.Random(77)

    for sp_name, want_cat, use_mega in [("CATS (Hybrid DINO+Mega)", True, True), ("DOGS (384d DINO)", False, False)]:
        sub = [r for r in val_recs if r["is_cat"] == want_cat][:70]
        gb, gh, qh, breeds = [], [], [], []
        for r in sub:
            res = build_body_crop(r)
            if res is None:
                continue
            crop, mask, gt_h = res
            bg_vec, hg_vec = extract_dual_embeddings(dino_sess, mega_sess, w_probe, b_probe, crop, mask, use_mega=use_mega)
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
            pb_vec, ph_vec = extract_dual_embeddings(dino_sess, mega_sess, w_probe, b_probe, portrait, pmask, use_mega=use_mega)
            gb.append(bg_vec)
            gh.append(hg_vec if hg_vec is not None else bg_vec)
            qh.append(ph_vec if ph_vec is not None else pb_vec)
            breeds.append("_".join(r["stem"].split("_")[:-1]))

        gb = np.asarray(gb, dtype=np.float32)
        gh = np.asarray(gh, dtype=np.float32)
        qh = np.asarray(qh, dtype=np.float32)
        n = len(gb)
        body_mat = qh @ gb.T
        head_mat = qh @ gh.T

        # Same-breed hard pairs (two pets sharing breed!)
        sb_pos_b, sb_pos_h, sb_neg_b, sb_neg_h = [], [], [], []
        tie_total = 0
        tie_before_ok = 0
        tie_after_ok = 0
        for i in range(n):
            sb_pos_b.append(float(body_mat[i, i]))
            sb_pos_h.append(float(head_mat[i, i]))
            rivals = [j for j in range(n) if j != i and breeds[j] == breeds[i]]
            if not rivals:
                continue
            best_riv = max(rivals, key=lambda j: body_mat[i, j])
            sb_neg_b.extend(float(body_mat[i, j]) for j in rivals)
            sb_neg_h.extend(float(head_mat[i, j]) for j in rivals)
            # Simulated close 2-pet household tie-break (|best - second| < 0.055)
            b_true = float(body_mat[i, i])
            b_riv = float(body_mat[i, best_riv])
            if abs(b_true - b_riv) < 0.055:
                tie_total += 1
                winner_before = i if b_true >= b_riv else best_riv
                if winner_before == i:
                    tie_before_ok += 1
                # Apply runner-up head override: headRunner >= 0.72 and headRunner >= headBest + 0.06
                h_true = float(head_mat[i, i])
                h_riv = float(head_mat[i, best_riv])
                h_win, h_run = (h_true, h_riv) if winner_before == i else (h_riv, h_true)
                run_id = best_riv if winner_before == i else i
                winner_after = run_id if (h_run >= 0.72 and h_run >= h_win + 0.06) else winner_before
                if winner_after == i:
                    tie_after_ok += 1

        # Sweep dual-head bonus threshold h_min in [0.80, 0.84, 0.86] so we pick zero-FP bonus
        pos_before = np.array(sb_pos_b)
        neg_before = np.array(sb_neg_b)
        th = 0.80 if use_mega else 0.79
        print(f"  [{sp_name:24s}] n={n} | Pos mean body={pos_before.mean():.3f} (>={th}: {100*(pos_before>=th).mean():.1f}%) | "
              f"Same-breed neg ({len(neg_before)} pairs): max={neg_before.max():.3f} fp@{th}={int((neg_before>=th).sum())} head_vetoed(<0.52)={sum(1 for h in sb_neg_h if h < 0.52)}/{len(sb_neg_h)}", flush=True)
        for h_min in [0.80, 0.84, 0.86]:
            def adj_h(bs, hs):
                if hs >= h_min:
                    return min(0.065, max(0.02, (hs - (h_min - 0.02)) * 0.35))
                if hs < 0.52 and bs < 0.90:
                    return -0.08
                return 0.0
            pos_a = np.array([b + adj_h(b, h) for b, h in zip(sb_pos_b, sb_pos_h)])
            neg_a = np.array([b + adj_h(b, h) for b, h in zip(sb_neg_b, sb_neg_h)])
            print(f"    dual_adj(h>={h_min:.2f}, veto<0.52): pos_mean={pos_a.mean():.3f} (>={th}: {100*(pos_a>=th).mean():.1f}%) | "
                  f"samebreed_max={neg_a.max():.3f} fp@{th}={int((neg_a>=th).sum())}", flush=True)
        if tie_total > 0:
            print(f"    Competing same-breed tie-break (|delta|<0.055, n={tie_total}): BEFORE={tie_before_ok}/{tie_total} ({100*tie_before_ok/tie_total:.1f}%) -> "
                  f"AFTER={tie_after_ok}/{tie_total} ({100*tie_after_ok/tie_total:.1f}%)", flush=True)


def fit_lr(X: np.ndarray, y: np.ndarray, reg: float) -> np.ndarray:
    w = np.zeros(X.shape[1], dtype=np.float64)
    reg_m = np.eye(X.shape[1]) * reg
    reg_m[0, 0] = 1e-4
    for _ in range(18):
        pr = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -20.0, 20.0)))
        wt = np.maximum(1e-6, pr * (1.0 - pr))
        w -= np.linalg.solve((X * wt[:, None]).T @ X + reg_m, X.T @ (pr - y) + reg_m @ w)
    return w


def add_interactions(X: np.ndarray) -> np.ndarray:
    # Base features: 0:bias, 1:(2p-1), 2:beforePrimary, 3:size, 4:sal, 5:dep, ..., 14:sal-maxSal, 15:dep-maxDep
    p = X[:, 1:2]
    sal = X[:, 4:5]
    size = X[:, 3:4]
    kept = X[:, 2:3]
    dep_gap = X[:, 15:16]
    inter = np.hstack([p * sal, p * size, p * kept, sal * dep_gap, p * dep_gap])
    return np.hstack([X, inter])


def fit_tanh_mlp(X: np.ndarray, y: np.ndarray, hidden: int = 6, l2: float = 0.03, steps: int = 550, lr: float = 0.05):
    rng = np.random.default_rng(20261217)
    d = X.shape[1]
    W1 = rng.normal(0.0, 0.25 / math.sqrt(d), size=(d, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, 0.25, size=(hidden,))
    b2 = 0.0
    m = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), 0.0]
    v = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), 0.0]
    n = float(len(y))
    for t in range(1, steps + 1):
        h = np.tanh(X @ W1 + b1)
        z = h @ W2 + b2
        pr = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        dz = (pr - y) / n
        gW2 = h.T @ dz + l2 * W2
        gb2 = float(dz.sum())
        dh = dz[:, None] * W2[None, :] * (1.0 - h * h)
        gW1 = X.T @ dh + l2 * W1
        gb1 = dh.sum(axis=0)
        grads = [gW1, gb1, gW2, gb2]
        params = [W1, b1, W2, b2]
        for idx in range(4):
            m[idx] = 0.9 * m[idx] + 0.1 * grads[idx]
            v[idx] = 0.999 * v[idx] + 0.001 * (grads[idx] * grads[idx])
            mh = m[idx] / (1.0 - 0.9 ** t)
            vh = v[idx] / (1.0 - 0.999 ** t)
            params[idx] = params[idx] - lr * mh / (np.sqrt(vh) + 1e-8)
        W1, b1, W2, b2 = params
    return W1, b1, W2, float(b2)


def pred_mlp(X: np.ndarray, params) -> np.ndarray:
    W1, b1, W2, b2 = params
    return 1.0 / (1.0 + np.exp(-np.clip(np.tanh(X @ W1 + b1) @ W2 + b2, -20.0, 20.0)))


def fit_gbdt_depth2(X: np.ndarray, y: np.ndarray, n_trees: int = 16, lr: float = 0.10, min_leaf: int = 14):
    # Logistic gradient boosting with depth-2 decision stumps/trees on 17 features
    p0 = float(np.clip(y.mean(), 0.05, 0.95))
    f0 = math.log(p0 / (1.0 - p0))
    F = np.full(len(y), f0, dtype=np.float64)
    trees = []

    def best_stump(X_s, g, h, idxs):
        if len(idxs) < 2 * min_leaf:
            return None
        G_tot, H_tot = g[idxs].sum(), h[idxs].sum()
        best_gain = 1e-6
        best = None
        for feat in range(1, X_s.shape[1]):
            vals = np.unique(np.quantile(X_s[idxs, feat], np.linspace(0.15, 0.85, 9)))
            for thr in vals:
                left = idxs[X_s[idxs, feat] <= thr]
                right = idxs[X_s[idxs, feat] > thr]
                if len(left) < min_leaf or len(right) < min_leaf:
                    continue
                GL, HL = g[left].sum(), h[left].sum()
                GR, HR = G_tot - GL, H_tot - HL
                gain = (GL * GL) / (HL + 8.0) + (GR * GR) / (HR + 8.0) - (G_tot * G_tot) / (H_tot + 8.0)
                if gain > best_gain:
                    best_gain = gain
                    best = (feat, float(thr), left, right)
        return best

    all_idx = np.arange(len(y))
    for _ in range(n_trees):
        pr = 1.0 / (1.0 + np.exp(-np.clip(F, -20.0, 20.0)))
        g = pr - y
        h = np.maximum(1e-6, pr * (1.0 - pr))
        sp = best_stump(X, g, h, all_idx)
        if sp is None:
            break
        f_root, t_root, L, R = sp
        node = [f_root, t_root, None, None]
        for side, sub in enumerate([L, R]):
            sub_sp = best_stump(X, g, h, sub)
            if sub_sp is None:
                val = -g[sub].sum() / (h[sub].sum() + 8.0)
                node[2 + side] = (val,)
            else:
                f2, t2, LL, RR = sub_sp
                vL = -g[LL].sum() / (h[LL].sum() + 8.0)
                vR = -g[RR].sum() / (h[RR].sum() + 8.0)
                node[2 + side] = (f2, float(t2), float(vL), float(vR))
        trees.append(node)
        for i in range(len(y)):
            sub = node[2] if X[i, node[0]] <= node[1] else node[3]
            step = sub[0] if len(sub) == 1 else (sub[2] if X[i, sub[0]] <= sub[1] else sub[3])
            F[i] += lr * step
    return f0, lr, trees


def pred_gbdt(X: np.ndarray, model) -> np.ndarray:
    f0, lr, trees = model
    out = np.full(len(X), f0, dtype=np.float64)
    for node in trees:
        f1, t1, left_sub, right_sub = node
        for i in range(len(X)):
            sub = left_sub if X[i, f1] <= t1 else right_sub
            step = sub[0] if len(sub) == 1 else (sub[2] if X[i, sub[0]] <= sub[1] else sub[3])
            out[i] += lr * step
    return 1.0 / (1.0 + np.exp(-np.clip(out, -20.0, 20.0)))


def load_hotel_steps_rows():
    import json
    from role_arbiter import B, features as arbiter_features, gates, records
    doc = json.loads((B / "role_bench_features.json").read_text(encoding="utf8"))
    base = {(r["photo_id"], r["face_idx"]): r for r in records("replay_before_aux.jsonl")}
    resp = {r["photo_id"]: r for r in records("vlm_bench/results_qwen35_2b_q40_q8mm_v1json.jsonl")}
    out = []
    for p in doc["photos"]:
        if p["photo_id"] != "HOTEL_STEPS":
            continue
        pid = p["photo_id"]
        fs = p["faces"]
        initial = [base[pid, f["idx"]] for f in fs]
        uncertain = [gates.classify_face_gate(p, f, r) == "UNCERTAIN" for f, r in zip(fs, initial)]
        kept = [int(r["pred_primary"]) for r in initial]
        small = [0.028 <= f["rel_w"] < 0.095 for f in fs]
        scene = p["scene_person_count"]
        probs = {i: resp[pid]["probs"].get(num) for num, i in resp[pid].get("num_to_face_idx", {}).items()}
        normal = (len(fs) >= 2 or p["has_no_fg"] or scene >= 2) and any(
            u and (not k or f["ai_saliency"] < 0.35) for u, k, f in zip(uncertain, kept, fs))
        extra = [(scene >= 4 or sum(small) >= 2) and s and k and not (normal and u)
                 for s, k, u in zip(small, kept, uncertain)]
        ask = bool(normal or any(extra))
        for i, f in enumerate(fs):
            idx = f["idx"]
            y = {"GROUP_MEMBER": 1, "SUBJECT": 1, "BYSTANDER": 0}.get(f["label"])
            q = probs.get(idx)
            k = kept[i]
            active = bool(ask and (uncertain[i] or extra[i]) and q is not None)
            old = k
            if active:
                old = int(q > (0.15 if extra[i] else 0.50)) if k else int(q >= 0.70)
            out.append(dict(pid=pid, idx=idx, y=y, q=q, old=old, k=k, active=active,
                            extra=extra[i], ask=ask, x=arbiter_features(fs, f, q, kept, scene, i)))
    return out


def part3_bystanders_arbiter_and_priors():
    print("\n==> PART 3: Bystanders — Holdout-Gated Non-Linear Arbiter vs 17-Weight Linear + Priors", flush=True)
    dev_all = [r for r in read_arbiter(False, "q8") if r["y"] is not None]
    v2_all = [r for r in read_arbiter(True, "q8") if r["y"] is not None]
    hotel_rows = load_hotel_steps_rows()

    def score(rows, preds):
        errs = sum(1 for r, p in zip(rows, preds) if p != r["y"])
        fp = sum(1 for r, p in zip(rows, preds) if p == 1 and r["y"] == 0)
        fn = sum(1 for r, p in zip(rows, preds) if p == 0 and r["y"] == 1)
        pos = sum(1 for r in rows if r["y"] == 1)
        neg = sum(1 for r in rows if r["y"] == 0)
        bal = 50.0 * ((pos - fn) / max(1, pos) + (neg - fp) / max(1, neg))
        return errs, 100.0 * (1.0 - errs / len(rows)), fp, fn, bal

    tr = [r for r in dev_all if r["active"]]
    pids_dev = sorted({r["pid"] for r in tr})

    def cv_score(fit_fn, pred_fn, feat_fn=lambda X: X):
        err = 0
        for fk in range(5):
            vp = set(pids_dev[fk::5])
            str_ = [r for r in tr if r["pid"] not in vp]
            sva_ = [r for r in tr if r["pid"] in vp]
            Xs = feat_fn(np.array([r["x"] for r in str_], dtype=np.float64))
            ys = np.array([r["y"] for r in str_], dtype=np.float64)
            Xv = feat_fn(np.array([r["x"] for r in sva_], dtype=np.float64))
            m = fit_fn(Xs, ys)
            pv = pred_fn(Xv, m) >= 0.50
            err += sum(1 for r, p in zip(sva_, pv) if int(p) != r["y"])
        return err

    X_dev_act = np.array([r["x"] for r in tr], dtype=np.float64)
    y_dev_act = np.array([r["y"] for r in tr], dtype=np.float64)

    # 1. Shipped 17-weight Linear Logistic
    cv_lin = cv_score(lambda X, y: fit_lr(X, y, 5.0), lambda X, w: 1.0 / (1.0 + np.exp(-np.clip(X @ w, -20.0, 20.0))))
    lin_v2 = [int(float(np.dot(r["x"], W_SHIPPED)) >= 0.0) if r["active"] else r["old"] for r in v2_all]
    lin_dev = [int(float(np.dot(r["x"], W_SHIPPED)) >= 0.0) if r["active"] else r["old"] for r in dev_all]
    lin_hot = [int(float(np.dot(r["x"], W_SHIPPED)) >= 0.0) if r["active"] else r["old"] for r in hotel_rows]
    b_err, b_acc, b_fp, b_fn, b_bal = score(v2_all, lin_v2)
    print(f"  [Shipped 17-w Linear   ] DEV_CV_act={cv_lin}/{len(tr)} | DEV={score(dev_all, lin_dev)[0]}/{len(dev_all)} | "
          f"LOCKED V2: err={b_err}/{len(v2_all)} ({b_acc:.2f}%) FP={b_fp} FN={b_fn} balAcc={b_bal:.2f}% | Hotel={score(hotel_rows, lin_hot)[0]}/{len(hotel_rows)}", flush=True)

    candidates = []

    # Candidate A: 22-feature Interaction Logistic (pick best reg strictly on DEV CV)
    best_r_inter = min([10.0, 25.0, 50.0, 80.0], key=lambda rg: cv_score(lambda X, y: fit_lr(X, y, rg), lambda X, w: 1.0 / (1.0 + np.exp(-np.clip(X @ w, -20.0, 20.0))), add_interactions))
    cv_int = cv_score(lambda X, y: fit_lr(X, y, best_r_inter), lambda X, w: 1.0 / (1.0 + np.exp(-np.clip(X @ w, -20.0, 20.0))), add_interactions)
    w_int = fit_lr(add_interactions(X_dev_act), y_dev_act, best_r_inter)
    candidates.append((f"Interaction LR (22w,reg={best_r_inter:.0f})", cv_int,
                       lambda rows: [int(float(np.dot(add_interactions(np.array([r["x"]]))[0], w_int)) >= 0.0) if r["active"] else r["old"] for r in rows]))

    # Candidate B: 2-Layer Tanh MLP (pick l2 strictly on DEV CV)
    best_l2_mlp = min([0.02, 0.05, 0.12], key=lambda l2: cv_score(lambda X, y: fit_tanh_mlp(X, y, 6, l2), pred_mlp))
    cv_mlp = cv_score(lambda X, y: fit_tanh_mlp(X, y, 6, best_l2_mlp), pred_mlp)
    mlp_m = fit_tanh_mlp(X_dev_act, y_dev_act, 6, best_l2_mlp)
    candidates.append((f"Tanh MLP (17->6->1,l2={best_l2_mlp})", cv_mlp,
                       lambda rows: [int(pred_mlp(np.array([r["x"] for r in rows]), mlp_m)[k] >= 0.50) if rows[k]["active"] else rows[k]["old"] for k in range(len(rows))]))

    # Candidate C: Depth-2 GBDT (pick n_trees strictly on DEV CV)
    best_nt = min([12, 20, 30], key=lambda nt: cv_score(lambda X, y: fit_gbdt_depth2(X, y, nt, 0.10, 14), pred_gbdt))
    cv_gbdt = cv_score(lambda X, y: fit_gbdt_depth2(X, y, best_nt, 0.10, 14), pred_gbdt)
    gbdt_m = fit_gbdt_depth2(X_dev_act, y_dev_act, best_nt, 0.10, 14)
    candidates.append((f"Depth-2 GBDT ({best_nt} trees)", cv_gbdt,
                       lambda rows: [int(pred_gbdt(np.array([r["x"] for r in rows]), gbdt_m)[k] >= 0.50) if rows[k]["active"] else rows[k]["old"] for k in range(len(rows))]))

    ship_winner = None
    for name, cv_e, pred_fn in candidates:
        dp = pred_fn(dev_all)
        vp = pred_fn(v2_all)
        hp = pred_fn(hotel_rows)
        de = score(dev_all, dp)[0]
        ve, vacc, vfp, vfn, vbal = score(v2_all, vp)
        he = score(hotel_rows, hp)[0]
        passes = (cv_e < cv_lin) and (ve < b_err) and (vbal >= b_bal) and (he <= score(hotel_rows, lin_hot)[0])
        print(f"  [{name:26s}] DEV_CV_act={cv_e}/{len(tr)} | DEV={de}/{len(dev_all)} | "
              f"LOCKED V2: err={ve}/{len(v2_all)} ({vacc:.2f}%) FP={vfp} FN={vfn} balAcc={vbal:.2f}% | Hotel={he}/{len(hotel_rows)} | gate={'PASS' if passes else 'REJECT'}", flush=True)
        if passes:
            ship_winner = (name, ve, vbal)
    print(f"  => Non-Linear Holdout Gate Verdict: {'SHIP ' + ship_winner[0] if ship_winner else 'KEEP 17-weight Linear Logistic Arbiter (no candidate strictly beat both DEV CV & Locked V2)'}", flush=True)

    # Borderline Gallery Prior & User Calibration verification on LOCKED V2 active faces (p in [0.25, 0.75])
    border = [r for r in v2_all if r["active"] and 0.25 <= ((r["x"][1] + 1.0) * 0.5) <= 0.75]
    raw_logits = [float(np.dot(r["x"], W_SHIPPED)) for r in border]
    flips_named = sum(1 for r, lg in zip(border, raw_logits) if lg < 0.0 <= (lg + 0.45))
    flips_rec = sum(1 for r, lg in zip(border, raw_logits) if lg < 0.0 <= (lg + 0.30))
    flips_trans = sum(1 for r, lg in zip(border, raw_logits) if lg >= 0.0 > (lg - 0.35))
    flips_cal_pos = sum(1 for r, lg in zip(border, raw_logits) if lg < 0.0 <= (lg + 0.35))
    flips_cal_neg = sum(1 for r, lg in zip(border, raw_logits) if lg >= 0.0 > (lg - 0.35))
    print(f"  [LOCKED V2 Borderline Priors, p in [0.25..0.75], n={len(border)}] named(+0.45) flips={flips_named}, recurring(+0.30) flips={flips_rec}, "
          f"transient(-0.35) flips={flips_trans}, calib(+-0.35) flips={flips_cal_pos}/{flips_cal_neg}", flush=True)


if __name__ == "__main__":
    part1_people_adaface_consolidation()
    part2_pets_same_breed_lookalikes()
    part3_bystanders_arbiter_and_priors()
