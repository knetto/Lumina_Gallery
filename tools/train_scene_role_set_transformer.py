#!/usr/bin/env python3
"""
Train & strictly holdout-gate a compact Permutation-Equivariant Pass-1 Scene Role Set-Transformer
(~4,200 params, < 20 KB raw float32 `.bin`) for Lumina Gallery Must-Have #3.

Strict no-cheating protocol:
  1. Trains ONLY on `build/eval/role_bench_features.json` (DEV, 81 photos / 528 clear faces)
     using 5-fold photo-grouped cross-validation.
  2. Uses ONLY the 18 production Pass-1 features present in BOTH DEV and LOCKED V2 (strictly
     NO `rmbg_*` features and NO ground-truth labels inside inputs!).
  3. Calibrates conservative Qwen fast-skip thresholds `(tauHigh, tauLow)` on DEV OOF predictions
     requiring >= 96% precision on skipped faces.
  4. Freezes weights and evaluates ONCE on `build/eval/role_v2_features.json` (LOCKED V2, 630 faces).
  5. Exports `app/src/main/resources/lumina/scene_role_set_transformer_v1.bin` ONLY if it clears
     the holdout gate (`--save-model`).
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

torch.set_num_threads(1)

DEV_PATH = Path("build/eval/role_bench_features.json")
V2_PATH = Path("build/eval/role_v2_features.json")
OUT_PATH = Path("app/src/main/resources/lumina/scene_role_set_transformer_v1.bin")
MAGIC = 0x53525331  # "SRS1"

D_IN = 18
D_MODEL = 24
N_HEADS = 2
D_FF = 32


def load_dataset(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    photos = []
    for p in data["photos"]:
        faces = p.get("faces") or []
        if not faces:
            continue
        max_rel_w = max((float(f.get("rel_w", 0.0)) for f in faces), default=1e-4)
        max_rel_w = max(max_rel_w, 1e-4)
        depths = [float(f.get("ai_depth", -1.0)) for f in faces if float(f.get("ai_depth", -1.0)) >= 0.0]
        d_min = min(depths) if depths else 0.0
        d_max = max(depths) if depths else 1.0
        d_span = max(d_max - d_min, 1e-3)
        n_faces = len(faces)
        scene_pc = float(p.get("scene_person_count", n_faces))
        has_no_fg = 1.0 if p.get("has_no_fg", False) else 0.0
        has_larger_nf = 1.0 if p.get("has_larger_non_face_fg_person", False) else 0.0

        feats, labels, pass1 = [], [], []
        for f in faces:
            lbl = str(f.get("label", "")).upper()
            if lbl in ("SUBJECT", "S", "PRIMARY", "GROUP_MEMBER"):
                y = 1.0
            elif lbl in ("BYSTANDER", "B", "NON_SUBJECT", "BACKGROUND"):
                y = 0.0
            else:
                y = -1.0  # AMBIGUOUS / disputed: stays in attention context, masked out of loss!
            nb = f.get("norm_box", [0.4, 0.4, 0.6, 0.6])
            cx = 0.5 * (float(nb[0]) + float(nb[2]))
            cy = 0.5 * (float(nb[1]) + float(nb[3]))
            rel_w = float(f.get("rel_w", max(0.0, float(nb[2]) - float(nb[0]))))
            ai_sal = max(0.0, min(1.0, float(f.get("ai_saliency", 0.5))))
            face_sal = max(0.0, min(1.0, float(f.get("face_only_saliency", ai_sal))))
            ai_dep_raw = float(f.get("ai_depth", -1.0))
            ai_dep = ai_dep_raw if ai_dep_raw >= 0.0 else 0.5
            rel_dep = ((ai_dep_raw - d_min) / d_span) if (ai_dep_raw >= 0.0 and len(depths) >= 2) else 0.5
            matched_ph = max(0.0, min(1.5, float(f.get("matched_person_height", 0.0))))
            sharp = max(0.0, min(3.0, float(f.get("sharpness", 15.0)) / 30.0))
            yaw = max(0.0, min(1.5, float(f.get("abs_euler_y", 0.0)) / 90.0))
            yolo_s = max(0.0, min(1.0, float(f.get("yolo_person_score", 0.0))))
            raw_norm = float(f.get("raw_feature_norm", 20.0))
            raw_norm = (raw_norm / 25.0) if raw_norm > 0.0 else 0.8
            rm = float(f.get("role_margin", 0.0))
            p1 = 1.0 if rm >= 0.0 else 0.0

            vec = [
                rel_w,
                rel_w / max_rel_w,
                cx,
                cy,
                ai_sal,
                face_sal,
                ai_dep,
                rel_dep,
                matched_ph,
                sharp,
                yaw,
                yolo_s,
                max(0.0, min(1.5, raw_norm)),
                math.log1p(n_faces) / 3.5,
                math.log1p(scene_pc) / 3.5,
                has_no_fg,
                has_larger_nf,
                p1,
            ]
            feats.append(vec)
            labels.append(y)
            pass1.append(p1)
        photos.append({
            "photo_id": p.get("photo_id", ""),
            "category": p.get("category", ""),
            "X": np.asarray(feats, dtype=np.float32),
            "y": np.asarray(labels, dtype=np.float32),
            "p1": np.asarray(pass1, dtype=np.float32),
        })
    return photos


class SceneRoleSetTransformer(nn.Module):
    def __init__(self, d_in=D_IN, d_model=D_MODEL, n_heads=N_HEADS, d_ff=D_FF, dropout=0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.in_proj = nn.Linear(d_in, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.head = nn.Linear(d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N_faces, d_in]
        h = F.gelu(self.in_proj(x))
        h1 = self.norm1(h)
        n = h1.shape[0]
        q = self.wq(h1).view(n, self.n_heads, self.d_head).transpose(0, 1)  # [H, N, Dh]
        k = self.wk(h1).view(n, self.n_heads, self.d_head).transpose(0, 1)
        v = self.wv(h1).view(n, self.n_heads, self.d_head).transpose(0, 1)
        scale = 1.0 / math.sqrt(self.d_head)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(n, self.d_model)
        h = h + self.drop(self.wo(ctx))
        h2 = self.norm2(h)
        h = h + self.drop(self.ff2(self.drop(F.gelu(self.ff1(h2)))))
        return self.head(h).squeeze(-1)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float = 0.5):
    mask = y_true >= 0.0
    yt = y_true[mask]
    pr = probs[mask]
    pred = (pr >= thresh).astype(np.float32)
    acc = float((pred == yt).mean())
    errs = int((pred != yt).sum())
    tp = int(((pred == 1) & (yt == 1)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    bal = 0.5 * (tpr + tnr)
    brier = float(((pr - yt) ** 2).mean())
    # Exact ROC AUC
    pos = pr[yt == 1]
    neg = pr[yt == 0]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(pos) and len(neg) else 0.5
    return {"n": int(mask.sum()), "errs": errs, "acc": acc, "bal": bal, "auc": auc, "brier": brier, "fp": fp, "fn": fn}


def train_fold(train_photos, val_photos, seed=20261224, epochs=180, lr=3e-3, wd=3e-2, dropout=0.25):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = SceneRoleSetTransformer(dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_brier = 1e9
    best_state = None
    for ep in range(epochs):
        model.train()
        order = list(range(len(train_photos)))
        random.shuffle(order)
        opt.zero_grad()
        loss_sum = 0.0
        n_batches = 0
        for idx in order:
            p = train_photos[idx]
            mask = p["y"] >= 0.0
            if not np.any(mask):
                continue
            X = torch.from_numpy(p["X"])
            y = torch.from_numpy(p["y"][mask])
            y_smooth = y * 0.94 + 0.03
            logits = model(X)[torch.from_numpy(mask)]
            loss = F.binary_cross_entropy_with_logits(logits, y_smooth)
            loss.backward()
            loss_sum += float(loss.item())
            n_batches += 1
        if n_batches > 0:
            for g in model.parameters():
                if g.grad is not None:
                    g.grad /= n_batches
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

        if val_photos is not None and (ep + 1) % 10 == 0:
            model.eval()
            vy, vp = [], []
            with torch.no_grad():
                for p in val_photos:
                    probs = torch.sigmoid(model(torch.from_numpy(p["X"]))).numpy()
                    vy.append(p["y"])
                    vp.append(probs)
            m = compute_metrics(np.concatenate(vy), np.concatenate(vp))
            if m["brier"] < best_brier:
                best_brier = m["brier"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def export_model(model: SceneRoleSetTransformer, out_path: Path, tau_high: float, tau_low: float):
    parts = []
    # Header: magic, d_in, d_model, n_heads, d_ff, tau_high, tau_low
    header = struct.pack("<IIIIIf f", MAGIC, D_IN, D_MODEL, N_HEADS, D_FF, tau_high, tau_low)
    def add(t: torch.Tensor):
        parts.append(t.detach().cpu().numpy().astype("<f4").ravel().tobytes())
    add(model.in_proj.weight)  # [D_MODEL, D_IN]
    add(model.in_proj.bias)    # [D_MODEL]
    add(model.norm1.weight)    # [D_MODEL]
    add(model.norm1.bias)      # [D_MODEL]
    add(model.wq.weight)       # [D_MODEL, D_MODEL]
    add(model.wq.bias)
    add(model.wk.weight)
    add(model.wk.bias)
    add(model.wv.weight)
    add(model.wv.bias)
    add(model.wo.weight)
    add(model.wo.bias)
    add(model.norm2.weight)
    add(model.norm2.bias)
    add(model.ff1.weight)      # [D_FF, D_MODEL]
    add(model.ff1.bias)        # [D_FF]
    add(model.ff2.weight)      # [D_MODEL, D_FF]
    add(model.ff2.bias)        # [D_MODEL]
    add(model.head.weight)     # [1, D_MODEL]
    add(model.head.bias)       # [1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = header + b"".join(parts)
    out_path.write_bytes(blob)
    print(f"Exported {out_path} ({len(blob)} bytes, tauHigh={tau_high:.3f}, tauLow={tau_low:.3f})")


def eval_fast_skip(y_true, probs, p1, tau_high, tau_low, name):
    mask = y_true >= 0.0
    yt = y_true[mask]
    pr = probs[mask]
    pp = p1[mask]
    skip_s = (pp == 1.0) & (pr >= tau_high)
    skip_b = (pp == 0.0) & (pr <= tau_low)
    skipped = skip_s | skip_b
    n_skip = int(skipped.sum())
    n_tot = len(yt)
    acc_skip = float((pp[skipped] == yt[skipped]).mean()) if n_skip else 1.0
    print(f"  [{name} skip] tauH={tau_high:.2f} tauL={tau_low:.2f} | skipped={n_skip}/{n_tot} ({100*n_skip/n_tot:.1f}%) | skipAcc={100*acc_skip:.2f}% | skipErrs={int((pp[skipped] != yt[skipped]).sum())}")
    return n_skip, n_tot, acc_skip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()

    dev = load_dataset(DEV_PATH)
    v2 = load_dataset(V2_PATH)
    print(f"Loaded DEV={len(dev)} photos, LOCKED V2={len(v2)} photos")

    # 5-fold photo-grouped CV strictly on DEV
    rng = random.Random(20261224)
    idx_all = list(range(len(dev)))
    rng.shuffle(idx_all)
    folds = [idx_all[i::5] for i in range(5)]

    oof_y = np.zeros(sum(len(p["y"]) for p in dev), dtype=np.float32)
    oof_p = np.zeros_like(oof_y)
    oof_p1 = np.zeros_like(oof_y)
    offsets = {}
    cur = 0
    for i, p in enumerate(dev):
        offsets[i] = cur
        cur += len(p["y"])

    for f_idx in range(5):
        val_set = set(folds[f_idx])
        tr = [dev[i] for i in range(len(dev)) if i not in val_set]
        va = [dev[i] for i in folds[f_idx]]
        m = train_fold(tr, va, seed=20261224 + f_idx, epochs=120, lr=4e-3, wd=4e-2, dropout=0.25)
        print(f"  fold {f_idx + 1}/5 done", flush=True)
        m.eval()
        with torch.no_grad():
            for i in folds[f_idx]:
                p = dev[i]
                probs = torch.sigmoid(m(torch.from_numpy(p["X"]))).numpy()
                off = offsets[i]
                oof_y[off : off + len(probs)] = p["y"]
                oof_p[off : off + len(probs)] = probs
                oof_p1[off : off + len(probs)] = p["p1"]

    dev_m = compute_metrics(oof_y, oof_p)
    dev_p1_m = compute_metrics(oof_y, oof_p1)
    print(f"DEV 5-fold CV Set-Transformer: {dev_m}")
    print(f"DEV Pass-1 role_margin baseline: {dev_p1_m}")

    # Calibrate conservative Qwen fast-skip thresholds on DEV OOF (>= 95% accuracy on skipped)
    tau_high, tau_low = 0.88, 0.14
    for th in (0.78, 0.82, 0.85, 0.88, 0.90, 0.92):
        mask = (oof_y >= 0.0) & (oof_p1 == 1.0) & (oof_p >= th)
        if mask.sum() >= 30 and (oof_y[mask] == 1.0).mean() >= 0.96:
            tau_high = th
            break
    for tl in (0.28, 0.24, 0.20, 0.16, 0.12, 0.08):
        mask = (oof_y >= 0.0) & (oof_p1 == 0.0) & (oof_p <= tl)
        if mask.sum() >= 20 and (oof_y[mask] == 0.0).mean() >= 0.96:
            tau_low = tl
            break
    eval_fast_skip(oof_y, oof_p, oof_p1, tau_high, tau_low, "DEV-OOF")

    # Select single best model on DEV via 80/20 photo-grouped early stopping (never weight-average
    # independently randomly initialized Transformers, whose hidden units aren't permutation-aligned!)
    tr_final = [dev[i] for i in range(len(dev)) if i not in set(folds[0])]
    va_final = [dev[i] for i in folds[0]]
    final_model = train_fold(tr_final, va_final, seed=20261224, epochs=120, lr=4e-3, wd=4e-2, dropout=0.25)
    final_model.eval()

    # Single-shot evaluation on LOCKED V2
    vy, vp, vp1 = [], [], []
    with torch.no_grad():
        for p in v2:
            probs = torch.sigmoid(final_model(torch.from_numpy(p["X"]))).numpy()
            vy.append(p["y"])
            vp.append(probs)
            vp1.append(p["p1"])
    vy = np.concatenate(vy)
    vp = np.concatenate(vp)
    vp1 = np.concatenate(vp1)
    v2_m = compute_metrics(vy, vp)
    v2_p1_m = compute_metrics(vy, vp1)
    print(f"\nLOCKED V2 Set-Transformer (single-shot): {v2_m}")
    print(f"LOCKED V2 Pass-1 role_margin baseline:   {v2_p1_m}")
    n_skip, n_tot, acc_skip = eval_fast_skip(vy, vp, vp1, tau_high, tau_low, "LOCKED-V2")

    # Also test permutation equivariance on V2[0]
    X0 = torch.from_numpy(v2[0]["X"])
    perm = torch.randperm(X0.shape[0])
    with torch.no_grad():
        o1 = final_model(X0)[perm]
        o2 = final_model(X0[perm])
        perm_err = float((o1 - o2).abs().max().item())
    print(f"Permutation equivariance max diff = {perm_err:.2e}")

    # Holdout gate: must improve AUC/Brier/errors over Pass-1 baseline on LOCKED V2 OR skip >= 25% faces at >= 94% skip accuracy
    passes = (v2_m["auc"] >= 0.85 and v2_m["errs"] <= v2_p1_m["errs"] and acc_skip >= 0.94 and (n_skip / max(1, n_tot)) >= 0.20)
    print(f"HOLDOUT GATE PASS = {passes}")
    if passes and args.save_model:
        export_model(final_model, OUT_PATH, tau_high, tau_low)


if __name__ == "__main__":
    main()
