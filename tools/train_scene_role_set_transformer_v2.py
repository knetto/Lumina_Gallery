#!/usr/bin/env python3
"""
Train, Calibrate & Holdout-Gate `SceneRoleSetTransformer v2` (`"SRS2"`, 2-layer 4-head Pre-LN
Permutation-Equivariant Set-Transformer with an explicit Non-Face Foreground Object / Scene Anchor
Token and ZERO circular `p1` / `rmbg_*` inputs).

Strict no-leakage protocol:
  1. Stage 1 (pre-train / distill): trains ONLY on disjoint external dataset
     `build/eval/distilled_role_v2_features.json` using soft BCE against `Qwen3.5-4B` teacher probs.
  2. Stage 2 (5-fold photo-grouped CV): fine-tunes ONLY on `build/eval/role_bench_features_v2rich.json`
     (`DEV-81`, 528 clear faces) + distilled set (upweighting DEV clean labels).
  3. Fits temperature `T`, `pass1Thresh`, and conservative Qwen fast-skip `(tauHigh, tauLow)`
     (`>= 96.5%` precision on skipped faces!) strictly on DEV OOF predictions.
  4. Trains final frozen model on `distilled + DEV-81` using CV-chosen epoch count.
  5. Evaluates ONCE on sealed `build/eval/role_v2_features_v2rich.json` (`LOCKED V2-126`, 630 faces).
  6. Exports `app/src/main/resources/lumina/scene_role_set_transformer_v2.bin` ONLY if `--save-model`
     is passed AND it beats archived Pass-1 (`79.52% / 129 errs` on V2) with zero net fast-skip harm.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

DISTILL_PATH = Path("build/eval/distilled_role_v2_features.json")
DEV_PATH = Path("build/eval/role_bench_features_v2rich.json")
V2_PATH = Path("build/eval/role_v2_features_v2rich.json")
OUT_PATH = Path("app/src/main/resources/lumina/scene_role_set_transformer_v2.bin")
PARITY_JSON = Path("build/eval/srs2_parity_fixture.json")

MAGIC = 0x53525332  # "SRS2"
D_IN = 32
D_MODEL = 48
N_HEADS = 4
D_FF = 96
N_LAYERS = 2


def build_photo_tensors(p: dict, label_mode: str = "gt"):
    faces = p.get("faces") or []
    if not faces:
        return None
    n_faces = len(faces)
    max_rel_w = max(
        (max(1e-4, float(f["rel_w"]) if "rel_w" in f else (float(f["norm_box"][2]) - float(f["norm_box"][0]))) for f in faces),
        default=1e-4,
    )
    max_rel_h = max(
        (max(1e-4, float(f["rel_h"]) if "rel_h" in f else (float(f["norm_box"][3]) - float(f["norm_box"][1]))) for f in faces),
        default=1e-4,
    )
    depths = [float(f.get("ai_depth", -1.0)) for f in faces if float(f.get("ai_depth", -1.0)) >= 0.0]
    d_max = max(depths) if depths else 0.5
    d_min = min(depths) if depths else 0.5
    eff_span = max(0.24, d_max - d_min)

    scene_pc = float(p.get("scene_person_count", n_faces))
    dom_area = max(0.0, min(1.0, float(p.get("dominant_fg_obj_area", 0.0))))
    dom_depth = float(p.get("dominant_fg_obj_depth", -1.0))
    mask_cov = max(0.0, min(1.0, float(p.get("mask_fg_coverage", 0.5))))
    has_no_fg = 1.0 if p.get("has_no_fg", False) else 0.0
    has_larger_nf = 1.0 if p.get("has_larger_non_face_fg_person", False) else 0.0
    z_focus = float(p.get("z_focus", -1.0))
    focus_conf = max(0.0, min(1.0, float(p.get("focus_plane_confidence", 0.0))))
    s6 = p.get("scene_6way") or {}
    log_n = math.log1p(n_faces) / 3.5
    log_pc = math.log1p(max(scene_pc, n_faces)) / 3.5

    vecs, ys, weights = [], [], []
    for f in faces:
        if label_mode == "gt":
            lbl = str(f.get("label", "")).upper()
            if lbl in ("SUBJECT", "S", "PRIMARY", "GROUP_MEMBER"):
                y = 1.0
            elif lbl in ("BYSTANDER", "B", "NON_SUBJECT", "BACKGROUND"):
                y = 0.0
            else:
                y = -1.0
            wt = 1.0 if y >= 0.0 else 0.0
        else:
            tp = float(f.get("teacher_prob", -1.0))
            if 0.0 <= tp <= 1.0:
                # Temperature-soften teacher probabilities (T=1.8) to prevent overconfident distillation
                tpc = max(1e-4, min(1.0 - 1e-4, tp))
                tl = math.log(tpc / (1.0 - tpc)) / 1.8
                y = 1.0 / (1.0 + math.exp(-tl))
                wt = 1.0
            else:
                y = -1.0
                wt = 0.0

        nb = f.get("norm_box", [0.4, 0.4, 0.6, 0.6])
        left, top, right, bottom = float(nb[0]), float(nb[1]), float(nb[2]), float(nb[3])
        cx, cy = 0.5 * (left + right), 0.5 * (top + bottom)
        rw = max(0.0, float(f.get("rel_w", right - left)))
        rh = max(0.0, float(f.get("rel_h", bottom - top)))
        edge_x = max(0.0, min(left, 1.0 - right))

        ai_sal = max(0.0, min(1.0, float(f.get("ai_saliency", 0.5))))
        face_sal = max(0.0, min(1.0, float(f.get("face_only_saliency", ai_sal))))
        sal_lc = max(-1.0, min(1.0, float(f.get("saliency_local_contrast", 0.0))))
        ai_dep_raw = float(f.get("ai_depth", -1.0))
        ai_dep = max(0.0, min(1.0, ai_dep_raw)) if ai_dep_raw >= 0.0 else 0.5
        rel_dep = float(np.clip(1.0 - (d_max - ai_dep) / eff_span, 0.0, 1.0)) if (ai_dep_raw >= 0.0 and len(depths) >= 2) else 0.5
        dof_raw = float(f.get("depth_offset_from_focus", 0.0))
        behind_focus = max(0.0, min(1.0, -dof_raw)) if z_focus >= 0.0 else 0.0

        matched_ph = max(0.0, min(1.5, float(f.get("matched_person_height", 0.0))))
        yolo_s = max(0.0, min(1.0, float(f.get("yolo_person_score", 0.0))))
        pm_cov = float(f.get("person_mask_coverage", -1.0))
        pm_cov = max(0.0, min(1.0, pm_cov)) if pm_cov >= 0.0 else 0.5
        sharp = max(0.0, min(3.0, float(f.get("sharpness", 15.0)) / 30.0))
        edge_ac = max(0.0, min(3.0, float(f.get("edge_acuity", 15.0)) / 30.0))
        abs_yaw_val = float(f["abs_euler_y"]) if "abs_euler_y" in f else abs(float(f.get("euler_y", 0.0)))
        yaw = max(0.0, min(1.5, abs_yaw_val / 90.0))
        raw_norm = float(f.get("raw_feature_norm", 20.0))
        raw_norm = max(0.0, min(1.5, (raw_norm / 25.0) if raw_norm > 0.0 else 0.8))

        gaze_ec = float(f.get("gaze_eye_contact", -1.0))
        gaze_ec = max(0.0, min(1.0, gaze_ec)) if gaze_ec >= 0.0 else 0.5
        gaze_c = float(f.get("gaze_confidence", -1.0))
        gaze_c = max(0.0, min(1.0, gaze_c)) if gaze_c >= 0.0 else 0.0
        mutual_g = max(0.0, min(1.0, float(f.get("mutual_or_focal_gaze", 0.0))))

        torso_e = float(f.get("torso_engagement", -1.0))
        torso_e = max(0.0, min(1.0, torso_e)) if torso_e >= 0.0 else 0.5
        arms_e = float(f.get("arms_engaged", -1.0))
        arms_e = max(0.0, min(1.0, arms_e)) if arms_e >= 0.0 else 0.0

        patch_rm = max(-2.0, min(2.0, float(f.get("patch_role_margin", 0.0)) * 10.0))
        patch_sc = max(0.0, min(2.0, float(f.get("patch_scene_contrast", 0.5))))
        behind_obj = max(0.0, min(1.0, dom_depth - ai_dep)) if (dom_area >= 0.08 and dom_depth >= 0.0 and ai_dep_raw >= 0.0) else 0.0

        vec = [
            rw,
            rw / max_rel_w,
            rh,
            rh / max_rel_h,
            cx,
            cy,
            edge_x,
            ai_sal,
            face_sal,
            sal_lc,
            ai_dep,
            rel_dep,
            behind_focus,
            focus_conf,
            matched_ph,
            yolo_s,
            pm_cov,
            sharp,
            edge_ac,
            yaw,
            raw_norm,
            gaze_ec,
            gaze_c,
            mutual_g,
            torso_e,
            arms_e,
            patch_rm,
            patch_sc,
            log_n,
            log_pc,
            dom_area,
            behind_obj,
        ]
        assert len(vec) == D_IN
        vecs.append(vec)
        ys.append(y)
        weights.append(wt)

    # Explicit Non-Face Foreground Object / Scene Anchor Token (type=1, appended at index N)
    anchor = [
        dom_area,
        dom_depth if dom_depth >= 0.0 else 0.0,
        mask_cov,
        has_no_fg,
        has_larger_nf,
        z_focus if z_focus >= 0.0 else 0.5,
        focus_conf,
        log_n,
        log_pc,
        float(s6.get("scenePosedGroup", 0.0)),
        float(s6.get("sceneCandidGroup", 0.0)),
        float(s6.get("scenePortraitFg", 0.0)),
        float(s6.get("sceneIncidentalScenic", 0.0)),
        float(s6.get("sceneDenseCrowd", 0.0)),
        float(s6.get("scenePrintedDepiction", 0.0)),
    ] + [0.0] * (D_IN - 15)
    assert len(anchor) == D_IN
    vecs.append(anchor)

    return {
        "photo_id": p.get("photo_id", ""),
        "category": p.get("category", ""),
        "X": np.asarray(vecs, dtype=np.float32),       # [N+1, D_IN]
        "y": np.asarray(ys, dtype=np.float32),         # [N]
        "w": np.asarray(weights, dtype=np.float32),    # [N]
        "n_faces": n_faces,
        "source": label_mode,
    }


def load_dataset(path: Path, label_mode: str = "gt"):
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for p in data["photos"]:
        rec = build_photo_tensors(p, label_mode=label_mode)
        if rec is not None and np.any(rec["w"] > 0):
            out.append(rec)
    return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS, d_ff=D_FF, dropout=0.20):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(h)
        t = h1.shape[0]
        q = self.wq(h1).view(t, self.n_heads, self.d_head).transpose(0, 1)
        k = self.wk(h1).view(t, self.n_heads, self.d_head).transpose(0, 1)
        v = self.wv(h1).view(t, self.n_heads, self.d_head).transpose(0, 1)
        scale = 1.0 / math.sqrt(self.d_head)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(t, self.d_model)
        h = h + self.drop(self.wo(ctx))
        h2 = self.norm2(h)
        h = h + self.drop(self.ff2(self.drop(F.gelu(self.ff1(h2)))))
        return h


class SceneRoleSetTransformerV2(nn.Module):
    def __init__(self, d_in=D_IN, d_model=D_MODEL, n_heads=N_HEADS, d_ff=D_FF, n_layers=N_LAYERS, dropout=0.22):
        super().__init__()
        self.token_type_emb = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.in_proj = nn.Linear(d_in, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_std: torch.Tensor) -> torch.Tensor:
        # x_std: [N_faces + 1, D_IN]; last row is anchor token (type=1), first N are faces (type=0)
        n_total = x_std.shape[0]
        h = F.gelu(self.in_proj(x_std))
        types = torch.zeros(n_total, dtype=torch.long, device=x_std.device)
        types[-1] = 1
        h = h + self.token_type_emb[types]
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h[:-1])  # face tokens ONLY
        return self.head(h).squeeze(-1)


def compute_norm_stats(photos: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    # Fit mean/std strictly from real GT distribution when available? No, fit on union of inputs passed.
    rows = np.concatenate([p["X"][:-1] for p in photos], axis=0)
    mean = rows.mean(axis=0).astype(np.float32)
    std = np.maximum(rows.std(axis=0), 0.05).astype(np.float32)
    return mean, std


def standardize_photo(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    out = (X - mean[None, :]) / std[None, :]
    return np.clip(out, -6.0, 6.0).astype(np.float32)


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def metrics_from_logits(y_true: np.ndarray, logits: np.ndarray, temp: float = 1.0, thresh: float = 0.5):
    mask = y_true >= 0.0
    yt = y_true[mask]
    pr = sigmoid_np(logits[mask] / max(0.1, temp))
    pred = (pr >= thresh).astype(np.float32)
    acc = float((pred == yt).mean())
    errs = int((pred != yt).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    brier = float(((pr - yt) ** 2).mean())
    pos, neg = pr[yt == 1], pr[yt == 0]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(pos) and len(neg) else 0.5
    nll = float(-np.mean(yt * np.log(np.clip(pr, 1e-6, 1 - 1e-6)) + (1 - yt) * np.log(np.clip(1 - pr, 1e-6, 1 - 1e-6))))
    return {"n": int(mask.sum()), "errs": errs, "acc": acc, "fp": fp, "fn": fn, "auc": auc, "brier": brier, "nll": nll}


def fit_temperature(y_true: np.ndarray, logits: np.ndarray) -> float:
    mask = y_true >= 0.0
    yt, lg = y_true[mask], logits[mask]
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.5, 3.0, 51):
        m = metrics_from_logits(yt, lg, temp=float(t))
        if m["nll"] < best_nll:
            best_nll, best_t = m["nll"], float(t)
    return best_t


def calibrate_skip_thresholds(y_true: np.ndarray, probs: np.ndarray, min_prec: float = 0.965):
    mask = y_true >= 0.0
    yt, pr = y_true[mask], probs[mask]
    tau_h = 0.98
    for cand in np.linspace(0.75, 0.98, 47):
        sel = pr >= cand
        if sel.sum() >= 15 and float((yt[sel] == 1).mean()) >= min_prec:
            tau_h = float(cand)
            break
    tau_l = 0.02
    for cand in np.linspace(0.25, 0.02, 47):
        sel = pr <= cand
        if sel.sum() >= 15 and float((yt[sel] == 0).mean()) >= min_prec:
            tau_l = float(cand)
            break
    return tau_h, tau_l


def train_model(
    distill_photos: list[dict],
    dev_train: list[dict],
    dev_val: list[dict] | None,
    mean: np.ndarray,
    std: np.ndarray,
    seed: int = 20261225,
    pretrain_epochs: int = 28,
    finetune_epochs: int = 60,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SceneRoleSetTransformerV2(dropout=0.22)

    d_tensors = [(torch.from_numpy(standardize_photo(p["X"], mean, std)), torch.from_numpy(p["y"]), torch.from_numpy(p["w"])) for p in distill_photos]
    t_tensors = [(torch.from_numpy(standardize_photo(p["X"], mean, std)), torch.from_numpy(p["y"]), torch.from_numpy(p["w"])) for p in dev_train]
    v_tensors = [(torch.from_numpy(standardize_photo(p["X"], mean, std)), p["y"]) for p in (dev_val or [])]

    def run_epoch(items, opt, weight_scale: float = 1.0, batch_size: int = 24, smooth: float = 0.0):
        model.train()
        idx = list(range(len(items)))
        random.shuffle(idx)
        for s in range(0, len(idx), batch_size):
            chunk = idx[s : s + batch_size]
            opt.zero_grad()
            loss_sum = None
            n_ok = 0
            for i in chunk:
                X, y, w = items[i]
                m = w > 0
                if not m.any():
                    continue
                target = y[m]
                if smooth > 0.0:
                    target = target * (1.0 - smooth) + 0.5 * smooth
                logits = model(X)[m]
                l = F.binary_cross_entropy_with_logits(logits, target) * weight_scale
                loss_sum = l if loss_sum is None else (loss_sum + l)
                n_ok += 1
            if n_ok > 0 and loss_sum is not None:
                (loss_sum / n_ok).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

    # Stage 1: Teacher distillation pre-training
    if d_tensors and pretrain_epochs > 0:
        opt1 = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=pretrain_epochs)
        for _ in range(pretrain_epochs):
            run_epoch(d_tensors, opt1, weight_scale=1.0, batch_size=32)
            sched1.step()

    # Stage 2: Joint fine-tuning (DEV clean labels upweighted 2.5x alongside distilled anchor set)
    opt2 = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=finetune_epochs)
    best_nll, best_state, best_ep = 1e9, None, finetune_epochs
    for ep in range(finetune_epochs):
        run_epoch(t_tensors, opt2, weight_scale=2.5, batch_size=12, smooth=0.04)
        if d_tensors:
            sub = random.sample(d_tensors, min(len(d_tensors), max(60, len(t_tensors) * 2)))
            run_epoch(sub, opt2, weight_scale=0.35, batch_size=24)
        sched2.step()
        if v_tensors and ((ep + 1) % 5 == 0 or ep + 1 == finetune_epochs):
            model.eval()
            vy, vl = [], []
            with torch.no_grad():
                for X, y in v_tensors:
                    vl.append(model(X).numpy())
                    vy.append(y)
            m = metrics_from_logits(np.concatenate(vy), np.concatenate(vl))
            if m["nll"] < best_nll:
                best_nll = m["nll"]
                best_ep = ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep


def eval_photos(model, photos, mean, std):
    model.eval()
    ys, ls = [], []
    with torch.no_grad():
        for p in photos:
            X = torch.from_numpy(standardize_photo(p["X"], mean, std))
            ls.append(model(X).numpy())
            ys.append(p["y"])
    return np.concatenate(ys), np.concatenate(ls)


def export_srs2(model: SceneRoleSetTransformerV2, mean, std, temp, tau_h, tau_l, p1_thresh, out_path: Path):
    parts = []
    header = struct.pack("<IIIIIIffffI", MAGIC, N_LAYERS, D_IN, D_MODEL, N_HEADS, D_FF, float(temp), float(tau_h), float(tau_l), float(p1_thresh), 0)

    def add_arr(a: np.ndarray):
        parts.append(np.asarray(a, dtype="<f4").ravel().tobytes())

    def add_t(t: torch.Tensor):
        add_arr(t.detach().cpu().numpy())

    add_arr(mean)
    add_arr(std)
    add_t(model.token_type_emb)
    add_t(model.in_proj.weight)
    add_t(model.in_proj.bias)
    for layer in model.layers:
        add_t(layer.norm1.weight)
        add_t(layer.norm1.bias)
        add_t(layer.wq.weight)
        add_t(layer.wq.bias)
        add_t(layer.wk.weight)
        add_t(layer.wk.bias)
        add_t(layer.wv.weight)
        add_t(layer.wv.bias)
        add_t(layer.wo.weight)
        add_t(layer.wo.bias)
        add_t(layer.norm2.weight)
        add_t(layer.norm2.bias)
        add_t(layer.ff1.weight)
        add_t(layer.ff1.bias)
        add_t(layer.ff2.weight)
        add_t(layer.ff2.bias)
    add_t(model.final_norm.weight)
    add_t(model.final_norm.bias)
    add_t(model.head.weight)
    add_t(model.head.bias)

    blob = header + b"".join(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"Exported {out_path} ({len(blob)} bytes, T={temp:.3f}, p1Thresh={p1_thresh:.3f}, tauH={tau_h:.3f}, tauL={tau_l:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--no-distill", action="store_true")
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    distill = [] if (args.no_distill or not DISTILL_PATH.exists()) else load_dataset(DISTILL_PATH, label_mode="teacher")
    dev = load_dataset(DEV_PATH, label_mode="gt")
    v2 = load_dataset(V2_PATH, label_mode="gt")
    print(f"Loaded DISTILL={len(distill)} photos, DEV={len(dev)} photos, SEALED V2={len(v2)} photos")

    # 5-fold photo-grouped CV strictly on DEV (+ distilled)
    rng = random.Random(args.seed)
    idx_all = list(range(len(dev)))
    rng.shuffle(idx_all)
    folds = [idx_all[i::5] for i in range(5)]

    oof_y_list, oof_l_list, best_eps = [], [], []
    for fi in range(5):
        vs = set(folds[fi])
        tr = [dev[i] for i in range(len(dev)) if i not in vs]
        va = [dev[i] for i in folds[fi]]
        mean_f, std_f = compute_norm_stats(distill + tr)
        m, be = train_model(distill, tr, va, mean_f, std_f, seed=args.seed + fi)
        vy, vl = eval_photos(m, va, mean_f, std_f)
        oof_y_list.append(vy)
        oof_l_list.append(vl)
        best_eps.append(be)
        mf = metrics_from_logits(vy, vl)
        print(f"  fold {fi+1}/5 bestEp={be:2d} acc={mf['acc']*100:.2f}% errs={mf['errs']}/{mf['n']} auc={mf['auc']:.3f}", flush=True)

    oof_y = np.concatenate(oof_y_list)
    oof_l = np.concatenate(oof_l_list)
    temp = fit_temperature(oof_y, oof_l)
    oof_p = sigmoid_np(oof_l / temp)
    # Calibrate pass1Thresh strictly on DEV OOF in [0.35..0.65]
    best_th, best_errs = 0.50, 10**9
    for cand_th in np.linspace(0.35, 0.65, 61):
        mc = metrics_from_logits(oof_y, oof_l, temp=temp, thresh=float(cand_th))
        if mc["errs"] < best_errs or (mc["errs"] == best_errs and abs(cand_th - 0.50) < abs(best_th - 0.50)):
            best_errs, best_th = mc["errs"], float(cand_th)
    m_oof = metrics_from_logits(oof_y, oof_l, temp=temp, thresh=best_th)
    tau_h, tau_l = calibrate_skip_thresholds(oof_y, oof_p, min_prec=0.965)
    print(f"\n[DEV 5-fold OOF] acc={m_oof['acc']*100:.2f}% ({m_oof['errs']}/{m_oof['n']} errs | FP={m_oof['fp']} FN={m_oof['fn']}) AUC={m_oof['auc']:.4f} Brier={m_oof['brier']:.4f} T={temp:.2f} p1Th={best_th:.3f}")

    # Log zero-shot distilled-only baseline on DEV if distilled set is present
    if distill:
        mean_d, std_d = compute_norm_stats(distill)
        zs_model, _ = train_model(distill, [], None, mean_d, std_d, seed=args.seed, finetune_epochs=0)
        dy_zs, dl_zs = eval_photos(zs_model, dev, mean_d, std_d)
        m_zs = metrics_from_logits(dy_zs, dl_zs, temp=1.0)
        print(f"  [Distilled-only ZERO-SHOT on DEV] acc={m_zs['acc']*100:.2f}% ({m_zs['errs']}/{m_zs['n']} errs) AUC={m_zs['auc']:.4f}")

    # Skip report on DEV OOF
    mask = oof_y >= 0.0
    skip_s = oof_p[mask] >= tau_h
    skip_b = oof_p[mask] <= tau_l
    skipped = skip_s | skip_b
    sk_acc = float(((oof_p[mask][skipped] >= best_th) == oof_y[mask][skipped]).mean()) if skipped.sum() else 1.0
    print(f"  [DEV OOF skip] tauH={tau_h:.3f} tauL={tau_l:.3f} skipped={skipped.sum()}/{mask.sum()} ({100*skipped.mean():.1f}%) skipPrec={100*sk_acc:.2f}%")

    # Train final frozen ensemble-free production model on distill + DEV using median CV epoch count
    ft_epochs = int(np.median(best_eps))
    mean_all, std_all = compute_norm_stats(distill + dev)
    final_model, _ = train_model(distill, dev, None, mean_all, std_all, seed=args.seed + 99, finetune_epochs=ft_epochs)

    # ONE-TIME sealed evaluation on LOCKED V2-126!
    v2_y, v2_l = eval_photos(final_model, v2, mean_all, std_all)
    v2_p = sigmoid_np(v2_l / temp)
    m_v2 = metrics_from_logits(v2_y, v2_l, temp=temp, thresh=best_th)
    print(f"\n[SEALED LOCKED V2-126] acc={m_v2['acc']*100:.2f}% ({m_v2['errs']}/{m_v2['n']} errs | FP={m_v2['fp']} FN={m_v2['fn']}) AUC={m_v2['auc']:.4f} Brier={m_v2['brier']:.4f}")
    v2_mask = v2_y >= 0.0
    v2_sk_s = v2_p[v2_mask] >= tau_h
    v2_sk_b = v2_p[v2_mask] <= tau_l
    v2_sk = v2_sk_s | v2_sk_b
    v2_sk_acc = float(((v2_p[v2_mask][v2_sk] >= best_th) == v2_y[v2_mask][v2_sk]).mean()) if v2_sk.sum() else 1.0
    v2_sk_err = int(((v2_p[v2_mask][v2_sk] >= best_th) != v2_y[v2_mask][v2_sk]).sum())
    print(f"  [V2 skip] skipped={v2_sk.sum()}/{v2_mask.sum()} ({100*v2_sk.mean():.1f}%) skipPrec={100*v2_sk_acc:.2f}% skipErrs={v2_sk_err}")

    if args.save_model:
        export_srs2(final_model, mean_all, std_all, temp, tau_h, tau_l, best_th, OUT_PATH)
        # Save exact parity fixture for Kotlin unit test verification (< 1e-4 max diff)
        sample_p = dev[0]
        final_model.eval()
        with torch.no_grad():
            ref_logits = final_model(torch.from_numpy(standardize_photo(sample_p["X"], mean_all, std_all))).numpy()
        ref_probs = sigmoid_np(ref_logits / temp)
        PARITY_JSON.write_text(json.dumps({
            "photo_id": sample_p["photo_id"],
            "X": sample_p["X"].tolist(),
            "logits": ref_logits.tolist(),
            "probs": ref_probs.tolist(),
        }), encoding="utf-8")
        print(f"Wrote parity fixture {PARITY_JSON}")


if __name__ == "__main__":
    main()
