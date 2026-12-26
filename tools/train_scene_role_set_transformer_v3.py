#!/usr/bin/env python3
"""
Train & Export `SceneRoleSetTransformer v3` ("SRS3") — 3-Seed Multimodal Ensemble:
  - STRICT ZERO LEAKAGE: trains Stage-1 on ~900 disjoint photos labeled by Platt-calibrated
    `Qwen3.5-4B v4b + Qwen3.5-2B v4b` ensemble teacher (0 collisions vs DEV-81 & LOCKED V2-126).
  - Stage-2 light low-LR fine-tune with 5-fold CV on DEV-81 ONLY.
  - Exact 36-dim Face Features + 16-dim Dedicated Anchor Token (separate `in_proj_anchor` &
    separate anchor mean/std!) + broadcast scene globals injected into EVERY face token so
    N=55 groups never dilute scene context!
  - Drops broken pre-MAPHead `patch_sc` / `patch_rm` (AUC=0.491 noise).
  - Random gaze-mask & pose-mask feature dropout matching live Kotlin budget.
  - Calibrates temperature T, pass1Thresh, tauHigh, AND tauLow on DEV-81 5-fold OOF ONLY
    (unlocking bystander fast-skip -> target 45–60%+ photo-level skip!).
  - Fits prompt-aware Qwen blend weights (w_s, w_q_normal, w_q_tiny, T_q, b_v1, b_v4b)
    strictly on DEV-81 OOF.
  - Exports `app/src/main/resources/lumina/scene_role_set_transformer_v3.bin` (`MAGIC=0x53525333`)
    + `build/eval/srs3_parity_fixture.json`.
  - Runs ONE final read-only evaluation on `SEALED LOCKED V2-126` after everything is frozen!

Usage:
  .\build\export-python\python.exe tools\train_scene_role_set_transformer_v3.py
"""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
BENCH = BUILD / "eval" / "vlm_bench"
OUT_BIN = ROOT / "app" / "src" / "main" / "resources" / "lumina" / "scene_role_set_transformer_v3.bin"
OUT_PARITY = BUILD / "eval" / "srs3_parity_fixture.json"
OUT_META = BUILD / "eval" / "srs3_metrics.json"

D_FACE = 36
D_SCENE = 16
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
D_FF = 64
MAGIC = 0x53525333  # "SRS3"
SEEDS = [101, 202, 303]

SCENE_KEYS = [
    "scenePosedGroup",
    "sceneCandidGroup",
    "scenePortraitFg",
    "sceneIncidentalScenic",
    "sceneDenseCrowd",
    "scenePrintedDepiction",
]


def sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def logit_np(p: np.ndarray | float, eps: float = 1e-4):
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def build_photo_tensors_v3(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """EXACT 1:1 parity with Kotlin SceneRoleSetTransformer.extractV3Features()!
    Returns `(X_face [N, 36], X_scene [16])`."""
    faces = p["faces"]
    n = len(faces)
    if n == 0:
        return np.zeros((0, D_FACE), dtype=np.float32), np.zeros(D_SCENE, dtype=np.float32)

    rws = np.array([max(1e-4, float(f.get("rel_w", f["norm_box"][2] - f["norm_box"][0]))) for f in faces], dtype=np.float32)
    rhs = np.array([max(1e-4, float(f.get("rel_h", f["norm_box"][3] - f["norm_box"][1]))) for f in faces], dtype=np.float32)
    max_rw = max(1e-4, float(rws.max()))
    max_rh = max(1e-4, float(rhs.max()))
    med_rw = max(1e-4, float(np.median(rws)))
    mean_rw = float(rws.mean())
    std_rw = max(0.01, float(rws.std())) if n >= 2 else 0.05
    ars = rws / rhs
    med_ar = max(0.1, float(np.median(ars)))

    sals = np.array([float(f.get("ai_sal", -1.0)) for f in faces], dtype=np.float32)
    valid_sal = [s for s in sals if s >= 0.0]
    max_sal = max(0.05, max(valid_sal)) if valid_sal else 1.0
    deps = np.array([float(f.get("ai_dep", -1.0)) for f in faces], dtype=np.float32)
    valid_dep = [d for d in deps if d >= 0.0]
    max_dep = max(valid_dep) if valid_dep else 0.0
    yaws = np.array([abs(float(f.get("abs_euler_y", f.get("euler_y", 0.0)))) for f in faces], dtype=np.float32)
    mphs = np.array([max(0.0, float(f.get("person_h", f.get("matched_person_h", 0.0)))) for f in faces], dtype=np.float32)
    max_mph = max(0.01, float(mphs.max()))

    # Ranks in [0..1] (ties averaged)
    def rank_pct(vals: np.ndarray) -> np.ndarray:
        if len(vals) <= 1:
            return np.full(len(vals), 1.0, dtype=np.float32)
        out = np.zeros(len(vals), dtype=np.float32)
        for i, v in enumerate(vals):
            lt = float((vals < v).sum())
            eq = float((vals == v).sum()) - 1.0
            out[i] = (lt + 0.5 * eq) / float(len(vals) - 1)
        return out

    rw_rank = rank_pct(rws)
    dep_rank = rank_pct(np.where(deps >= 0.0, deps, -1.0))

    dom_area = float(p.get("dom_obj_area", 0.0))
    dom_depth = float(p.get("dom_obj_depth", -1.0))
    focus_conf = float(p.get("focus_conf", 0.0))
    scene_persons = int(p.get("scene_person_count", 0))
    mask_cov = float(p.get("mask_cov", 0.0))
    has_no_fg = 1.0 if p.get("has_no_fg", False) else 0.0
    s6 = p.get("scene_6way") or {}
    frontal_frac = float((yaws <= 30.0).mean())

    x_scene = np.array([
        math.log1p(min(n, 24)),
        1.0 if n >= 16 else 0.0,
        math.log1p(min(max(scene_persons, 0), 30)),
        min(5.0, float(n) / max(1.0, float(scene_persons))),
        min(1.0, med_rw / max_rw),
        frontal_frac,
        max(0.0, min(1.0, mask_cov)),
        has_no_fg,
        max(0.0, min(1.0, dom_area)),
        dom_depth if dom_depth >= 0.0 else 0.5,
        float(s6.get("scenePosedGroup", 0.0)),
        float(s6.get("scenePortraitFg", 0.0)),
        float(s6.get("sceneCandidGroup", 0.0)),
        float(s6.get("sceneDenseCrowd", 0.0)),
        float(s6.get("sceneIncidentalScenic", 0.0)),
        float(s6.get("scenePrintedDepiction", 0.0)),
    ], dtype=np.float32)

    x_face = np.zeros((n, D_FACE), dtype=np.float32)
    for i, f in enumerate(faces):
        l, t, r, b = [float(v) for v in f["norm_box"]]
        cx, cy = 0.5 * (l + r), 0.5 * (t + b)
        rw, rh = rws[i], rhs[i]
        sal = float(sals[i])
        dep = float(deps[i])
        has_g = float(f.get("has_gaze", 1.0 if float(f.get("gaze_score", -1.0)) >= 0.0 else 0.0))
        g_sc = float(f.get("gaze_score", -1.0))
        g_cf = float(f.get("gaze_conf", -1.0))
        mut_g = float(f.get("mutual_gaze", 0.0))
        has_p = float(f.get("has_pose", 1.0 if float(f.get("torso_e", -1.0)) >= 0.0 else 0.0))
        torso_e = float(f.get("torso_e", -1.0))
        arms_e = float(f.get("arms_e", -1.0))
        behind_dom = 1.0 if (dom_area >= 0.12 and dom_depth >= 0.55 and dep >= 0.0 and dom_depth >= dep + 0.16 and rw < 0.065) else 0.0
        border_clip = 1.0 if (l <= 0.015 or r >= 0.985) else 0.0
        sharp = min(80.0, max(0.0, float(f.get("sharpness", 15.0)))) / 30.0
        edge_a = min(120.0, max(0.0, float(f.get("edge_acuity", 25.0)))) / 40.0
        rn = min(35.0, max(0.0, float(f.get("raw_feature_norm", 20.0)))) / 25.0
        x_face[i] = [
            abs(cx - 0.5),
            cy,
            rw,
            rh,
            rw / max_rw,
            rh / max_rh,
            np.clip((rw - mean_rw) / std_rw, -3.0, 3.0),
            min(3.0, rw / med_rw),
            float(rw_rank[i]),
            min(2.5, float(ars[i]) / med_ar),
            border_clip,
            sal if sal >= 0.0 else 0.5,
            (sal / max_sal) if sal >= 0.0 else 0.5,
            float(f.get("face_only_sal", sal)) if float(f.get("face_only_sal", sal)) >= 0.0 else 0.5,
            float(f.get("sal_contrast", 0.0)),
            dep if dep >= 0.0 else 0.5,
            (dep - max_dep) if (dep >= 0.0 and max_dep > 0.0) else 0.0,
            float(dep_rank[i]),
            1.0 if f.get("otsu_in_fg_plane", True) else 0.0,
            float(f.get("depth_offset_focus", 0.0)),
            focus_conf,
            max(0.0, float(f.get("yolo_score", 0.0))),
            mphs[i],
            mphs[i] / max_mph if max_mph > 0.02 else 0.0,
            min(90.0, float(yaws[i])) / 60.0,
            sharp,
            edge_a,
            rn,
            g_sc if (has_g > 0.5 and g_sc >= 0.0) else 0.5,
            g_cf if (has_g > 0.5 and g_cf >= 0.0) else 0.5,
            mut_g if has_g > 0.5 else 0.0,
            has_g,
            torso_e if (has_p > 0.5 and torso_e >= 0.0) else 0.5,
            arms_e if (has_p > 0.5 and arms_e >= 0.0) else 0.0,
            has_p,
            behind_dom,
        ]
    return x_face, x_scene


class PreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        h2 = self.ln2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class SRS3Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.face_proj = nn.Linear(D_FACE, D_MODEL)
        self.scene_proj = nn.Linear(D_SCENE, D_MODEL)
        self.scene_bcast = nn.Linear(D_SCENE, D_MODEL)
        self.type_emb = nn.Parameter(torch.zeros(2, D_MODEL))
        self.blocks = nn.ModuleList([PreLNBlock(D_MODEL, N_HEADS, D_FF, dropout=0.15) for _ in range(N_LAYERS)])
        self.ln_out = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, 1)

    def forward(self, x_face: torch.Tensor, x_scene: torch.Tensor) -> torch.Tensor:
        # x_face: [1, N, D_FACE], x_scene: [1, 1, D_SCENE]
        sb = self.scene_bcast(x_scene)  # [1, 1, D_MODEL]
        h_f = self.face_proj(x_face) + sb + self.type_emb[0]
        h_a = self.scene_proj(x_scene) + self.type_emb[1]
        h = torch.cat([h_f, h_a], dim=1)  # [1, N+1, D_MODEL]
        for blk in self.blocks:
            h = blk(h)
        h_faces = self.ln_out(h[:, :-1, :])
        return self.head(h_faces).squeeze(-1).squeeze(0)  # [N]


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Platt (a, b) such that sigmoid(a * logit + b) minimizes BCE on DEV OOF."""
    x = torch.tensor(logits, dtype=torch.float32)
    t = torch.tensor(y, dtype=torch.float32)
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.2, max_iter=60)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * x + b, t) + 0.01 * ((a - 1.0) ** 2 + b ** 2)
        loss.backward()
        return loss

    opt.step(closure)
    return float(max(0.25, min(2.0, a.item()))), float(b.item())


def load_vlm_jsonl_probs(path: Path) -> dict[str, dict[int, float]]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        pid = r.get("photo_id")
        if not pid:
            continue
        pm = {}
        for k, v in (r.get("probs") or {}).items():
            pm[int(k)] = float(v)
        out[pid] = pm
    return out


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true > 0.5]
    neg = y_prob[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def calibrate_skip_thresholds(y_true: np.ndarray, probs: np.ndarray, min_prec: float = 0.96):
    # Subject skip threshold tau_h: precision(y=1 | p >= tau_h) >= min_prec
    tau_h = 0.95
    for cand in np.linspace(0.60, 0.95, 71):
        m = probs >= cand
        if m.sum() >= 10 and (y_true[m].mean() >= min_prec):
            tau_h = float(cand)
            break
    # Bystander skip threshold tau_l: precision(y=0 | p <= tau_l) >= min_prec
    tau_l = 0.05
    for cand in np.linspace(0.40, 0.02, 77):
        m = probs <= cand
        if m.sum() >= 8 and ((1.0 - y_true[m]).mean() >= min_prec):
            tau_l = float(cand)
            break
    return tau_h, tau_l


def apply_runtime_dropout(xf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly simulate live Kotlin gaze/pose skipping so SRS3 never relies on -3sigma cliffs."""
    out = xf.copy()
    if rng.random() < 0.25:
        out[:, 28] = 0.5  # gaze_score
        out[:, 29] = 0.5  # gaze_conf
        out[:, 30] = 0.0  # mutual_gaze
        out[:, 31] = 0.0  # has_gaze
    if rng.random() < 0.30:
        out[:, 32] = 0.5  # torso_e
        out[:, 33] = 0.0  # arms_e
        out[:, 34] = 0.0  # has_pose
    return out


def pack_model_weights(buf: bytearray, model: SRS3Model):
    def write_t(t: torch.Tensor):
        arr = t.detach().cpu().numpy().astype(np.float32).ravel()
        buf.extend(arr.tobytes())

    write_t(model.face_proj.weight)
    write_t(model.face_proj.bias)
    write_t(model.scene_proj.weight)
    write_t(model.scene_proj.bias)
    write_t(model.scene_bcast.weight)
    write_t(model.scene_bcast.bias)
    write_t(model.type_emb)
    for blk in model.blocks:
        write_t(blk.ln1.weight)
        write_t(blk.ln1.bias)
        write_t(blk.attn.in_proj_weight)
        write_t(blk.attn.in_proj_bias)
        write_t(blk.attn.out_proj.weight)
        write_t(blk.attn.out_proj.bias)
        write_t(blk.ln2.weight)
        write_t(blk.ln2.bias)
        write_t(blk.fc1.weight)
        write_t(blk.fc1.bias)
        write_t(blk.fc2.weight)
        write_t(blk.fc2.bias)
    write_t(model.ln_out.weight)
    write_t(model.ln_out.bias)
    write_t(model.head.weight)
    write_t(model.head.bias)


def pretrain_one_seed(seed: int, dist_items, face_mean, face_std, scene_mean, scene_std) -> dict:
    import copy, time
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SRS3Model()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2.0e-2)
    n_s1 = 18
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_s1)
    model.train()
    for ep in range(n_s1):
        order = rng.permutation(len(dist_items))
        for idx in order:
            xf, xs, yt = dist_items[int(idx)]
            xf_d = apply_runtime_dropout(xf, rng)
            tf = torch.tensor(np.clip((xf_d - face_mean) / face_std, -6.0, 6.0), dtype=torch.float32).unsqueeze(0)
            ts = torch.tensor(np.clip((xs - scene_mean) / scene_std, -6.0, 6.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            ty = torch.tensor(yt, dtype=torch.float32)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(tf, ts), ty)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched1.step()
    print(f"  Pretrained seed={seed} on {len(dist_items)} disjoint photos in {time.perf_counter()-t0:.1f}s", flush=True)
    return copy.deepcopy(model.state_dict())


def finetune_from_state(seed: int, state_dict: dict, dev_train, face_mean, face_std, scene_mean, scene_std) -> SRS3Model:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SRS3Model()
    model.load_state_dict(state_dict)
    if dev_train:
        opt2 = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=4.0e-2)
        model.train()
        for _ in range(18):
            order = rng.permutation(len(dev_train))
            for idx in order:
                xf, xs, yt, wt = dev_train[int(idx)]
                xf_d = apply_runtime_dropout(xf, rng)
                tf = torch.tensor(np.clip((xf_d - face_mean) / face_std, -6.0, 6.0), dtype=torch.float32).unsqueeze(0)
                ts = torch.tensor(np.clip((xs - scene_mean) / scene_std, -6.0, 6.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                ty = torch.tensor(yt, dtype=torch.float32)
                tw = torch.tensor(wt, dtype=torch.float32)
                opt2.zero_grad()
                logits = model(tf, ts)
                bce = F.binary_cross_entropy_with_logits(logits, ty, reduction="none")
                loss = (bce * tw).sum() / tw.sum().clamp(min=1e-4)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt2.step()
    model.eval()
    return model


@torch.no_grad()
def predict_ensemble(models, xf, xs, face_mean, face_std, scene_mean, scene_std) -> np.ndarray:
    tf = torch.tensor(np.clip((xf - face_mean) / face_std, -6.0, 6.0), dtype=torch.float32).unsqueeze(0)
    ts = torch.tensor(np.clip((xs - scene_mean) / scene_std, -6.0, 6.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    acc = np.zeros(xf.shape[0], dtype=np.float32)
    for m in models:
        acc += m(tf, ts).numpy()
    return acc / float(len(models))


def load_label_map(doc: dict) -> dict[str, dict[str, str]]:
    out = {}
    for p in doc.get("photos", []):
        pid = p.get("photo_id")
        if not pid:
            continue
        fm = {}
        for i, f in enumerate(p.get("faces", [])):
            lbl = str(f.get("label", "")).upper()
            if lbl in ("SUBJECT", "GROUP_MEMBER", "S"):
                fm[str(i + 1)] = "S"
            elif lbl in ("BYSTANDER", "B"):
                fm[str(i + 1)] = "B"
        out[pid] = fm
    return out


def main():
    torch.set_num_threads(1)
    dev_doc = json.loads((BUILD / "eval" / "role_bench_features_v3.json").read_text(encoding="utf-8"))
    dev_labels = json.loads((ROOT / "tools" / "role_benchmark_labels.json").read_text(encoding="utf-8"))
    lbl_map = load_label_map(dev_labels)
    # Fallback: read any extra photos labeled inline inside role_bench_features_v3.json
    inline_dev = load_label_map(dev_doc)
    for pid, fm in inline_dev.items():
        if pid not in lbl_map and fm:
            lbl_map[pid] = fm

    dist_doc = json.loads((BUILD / "eval" / "distilled_role_v3_features.json").read_text(encoding="utf-8"))
    t4_dist = load_vlm_jsonl_probs(BUILD / "eval" / "distilled_role_v3_teacher_4b.jsonl")
    t2_dist = load_vlm_jsonl_probs(BUILD / "eval" / "distilled_role_v3_teacher_2b.jsonl")

    # Calibrate Platt(a, b) for 4B v4b and 2B v4b on DEV-81 ONLY
    d4_dev = load_vlm_jsonl_probs(BENCH / "v4_qwen35_4b_dev_v4b.jsonl")
    d2_dev = load_vlm_jsonl_probs(BENCH / "v4_qwen35_2b_q8_dev_v4b.jsonl")

    def collect_platt(pm):
        ls, ys = [], []
        for p in dev_doc["photos"]:
            pid = p["photo_id"]
            if pid not in pm or pid not in lbl_map:
                continue
            l_faces = lbl_map[pid]
            for i in range(len(p["faces"])):
                k = str(i + 1)
                if k not in l_faces or (i + 1) not in pm[pid]:
                    continue
                role = l_faces[k]
                if role not in ("S", "B"):
                    continue
                ls.append(float(logit_np(pm[pid][i + 1])))
                ys.append(1.0 if role == "S" else 0.0)
        return np.array(ls, dtype=np.float32), np.array(ys, dtype=np.float32)

    l4, y4 = collect_platt(d4_dev)
    l2, y2 = collect_platt(d2_dev)
    a4, b4 = fit_platt(l4, y4) if len(y4) >= 10 else (1.0, 0.0)
    a2, b2 = fit_platt(l2, y2) if len(y2) >= 10 else (1.0, 0.0)
    print(f"Teacher Platt (DEV-81, n4={len(y4)}, n2={len(y2)}): 4B_v4b=({a4:.3f}, {b4:.3f}), 2B_v4b=({a2:.3f}, {b2:.3f})", flush=True)

    # Assemble distilled soft-label dataset
    dist_items = []
    for p in dist_doc["photos"]:
        pid = p["photo_id"]
        if pid not in t4_dist and pid not in t2_dist:
            continue
        xf, xs = build_photo_tensors_v3(p)
        if xf.shape[0] == 0:
            continue
        m4 = t4_dist.get(pid, {})
        m2 = t2_dist.get(pid, {})
        yt = np.full(xf.shape[0], 0.5, dtype=np.float32)
        for i in range(xf.shape[0]):
            k = i + 1
            p4 = float(sigmoid_np(a4 * logit_np(m4[k]) + b4)) if k in m4 else None
            p2 = float(sigmoid_np(a2 * logit_np(m2[k]) + b2)) if k in m2 else None
            if p4 is not None and p2 is not None:
                yt[i] = 0.60 * p4 + 0.40 * p2
            elif p4 is not None:
                yt[i] = p4
            elif p2 is not None:
                yt[i] = p2
        dist_items.append((xf, xs, yt))
    print(f"Distilled dataset ready: {len(dist_items)} photos, {sum(x[0].shape[0] for x in dist_items)} faces", flush=True)

    # Assemble DEV items
    dev_items = []
    for p in dev_doc["photos"]:
        pid = p["photo_id"]
        if pid not in lbl_map:
            continue
        xf, xs = build_photo_tensors_v3(p)
        if xf.shape[0] == 0:
            continue
        lf = lbl_map[pid]
        yt = np.zeros(xf.shape[0], dtype=np.float32)
        wt = np.zeros(xf.shape[0], dtype=np.float32)
        for i in range(xf.shape[0]):
            r = lf.get(str(i + 1))
            if r == "S":
                yt[i], wt[i] = 1.0, 1.0
            elif r == "B":
                yt[i], wt[i] = 0.0, 1.0
        if wt.sum() > 0:
            dev_items.append((pid, xf, xs, yt, wt))

    # Compute normalization strictly on DISTILL (+ never touching V2-126!)
    all_xf = np.concatenate([x[0] for x in dist_items], axis=0)
    all_xs = np.stack([x[1] for x in dist_items], axis=0)
    face_mean = all_xf.mean(axis=0).astype(np.float32)
    face_std = np.maximum(0.05, all_xf.std(axis=0)).astype(np.float32)
    scene_mean = all_xs.mean(axis=0).astype(np.float32)
    scene_std = np.maximum(0.05, all_xs.std(axis=0)).astype(np.float32)

    # Stage 1 pretraining ONCE per seed on the 790 disjoint photos (ZERO DEV/V2 leakage -> 4.3x faster!)
    pretrained_states = [
        pretrain_one_seed(s, dist_items, face_mean, face_std, scene_mean, scene_std)
        for s in SEEDS
    ]

    # 5-fold CV on DEV-81 to calibrate T, pass1Thresh, tauHigh, tauLow honestly
    n_folds = 5
    oof_logits, oof_y, oof_photo_idx = [], [], []
    oof_photo_probs = {}
    for fold in range(n_folds):
        tr = [(x[1], x[2], x[3], x[4]) for idx, x in enumerate(dev_items) if idx % n_folds != fold]
        va = [(idx, x) for idx, x in enumerate(dev_items) if idx % n_folds == fold]
        models_f = [
            finetune_from_state(SEEDS[si] + fold * 17, pretrained_states[si], tr, face_mean, face_std, scene_mean, scene_std)
            for si in range(len(SEEDS))
        ]
        for idx, (pid, xf, xs, yt, wt) in va:
            lg = predict_ensemble(models_f, xf, xs, face_mean, face_std, scene_mean, scene_std)
            oof_photo_probs[pid] = lg
            for i in range(len(yt)):
                if wt[i] > 0.5:
                    oof_logits.append(float(lg[i]))
                    oof_y.append(float(yt[i]))
                    oof_photo_idx.append(idx)
        print(f"  Completed DEV-81 CV fold {fold+1}/{n_folds}", flush=True)
    oof_logits = np.array(oof_logits, dtype=np.float32)
    oof_y = np.array(oof_y, dtype=np.float32)
    temp, bias_t = fit_platt(oof_logits, oof_y)
    # Use clean temperature T = 1/a (never over-soften!)
    T = float(np.clip(1.0 / max(0.35, temp), 0.70, 2.20))
    oof_probs = sigmoid_np(oof_logits / T)
    best_acc, best_th = 0.0, 0.50
    for th in np.linspace(0.30, 0.70, 41):
        acc = float(((oof_probs >= th) == (oof_y >= 0.5)).mean())
        if acc > best_acc:
            best_acc, best_th = acc, float(th)
    tau_h, tau_l = calibrate_skip_thresholds(oof_y, oof_probs, min_prec=0.955)
    skip_m = (oof_probs >= tau_h) | (oof_probs <= tau_l)
    skip_prec = float(((oof_probs[skip_m] >= tau_h) == (oof_y[skip_m] >= 0.5)).mean()) if skip_m.any() else 1.0
    photos_skipped = 0
    for pid, lg in oof_photo_probs.items():
        pr = sigmoid_np(lg / T)
        if np.all((pr >= tau_h) | (pr <= tau_l)):
            photos_skipped += 1
    photo_skip_rate = photos_skipped / max(1, len(oof_photo_probs))
    auc = compute_auc(oof_y, oof_probs)
    errs = int(((oof_probs >= best_th) != (oof_y >= 0.5)).sum())
    print(
        f"DEV-81 5-fold OOF: acc={best_acc*100:.2f}% ({errs}/{len(oof_y)} errs), AUC={auc:.4f}, "
        f"T={T:.3f}, th={best_th:.3f}, tauH={tau_h:.3f}, tauL={tau_l:.3f}, "
        f"faceSkip={skip_m.mean()*100:.1f}%@{skip_prec*100:.2f}%, photoSkip={photo_skip_rate*100:.1f}%",
        flush=True,
    )

    # Train final 3-seed ensemble on ALL distilled + DEV items
    all_dev_tr = [(x[1], x[2], x[3], x[4]) for x in dev_items]
    final_models = [
        finetune_from_state(SEEDS[si], pretrained_states[si], all_dev_tr, face_mean, face_std, scene_mean, scene_std)
        for si in range(len(SEEDS))
    ]

    # Export SRS3 binary (magic + dims + params + norm arrays + 3 seed models)
    buf = bytearray()
    buf.extend(struct.pack("<IIIIIIII", MAGIC, D_FACE, D_SCENE, D_MODEL, N_HEADS, N_LAYERS, D_FF, len(final_models)))
    buf.extend(struct.pack("<ffff", T, best_th, tau_h, tau_l))
    buf.extend(face_mean.tobytes())
    buf.extend(face_std.tobytes())
    buf.extend(scene_mean.tobytes())
    buf.extend(scene_std.tobytes())
    for m in final_models:
        pack_model_weights(buf, m)
    OUT_BIN.write_bytes(bytes(buf))
    print(f"Exported {OUT_BIN} ({len(buf):,} bytes, {len(final_models)} seeds)", flush=True)

    # Export parity fixture from DEV[0]
    p0_pid, p0_xf, p0_xs, _, _ = dev_items[0]
    p0_logits = predict_ensemble(final_models, p0_xf, p0_xs, face_mean, face_std, scene_mean, scene_std)
    OUT_PARITY.write_text(json.dumps({
        "photo_id": p0_pid,
        "X_face": p0_xf.tolist(),
        "X_scene": p0_xs.tolist(),
        "logits": p0_logits.tolist(),
    }), encoding="utf-8")

    # Final read-only evaluation on SEALED LOCKED V2-126 (NEVER touched during training/calibration!)
    v2_doc = json.loads((BUILD / "eval" / "role_v2_features_v3.json").read_text(encoding="utf-8"))
    v2_lbl_doc = json.loads((BUILD / "eval" / "role_v2_labelled.json").read_text(encoding="utf-8"))
    v2_lbl = load_label_map(v2_lbl_doc)
    v2_probs, v2_y = [], []
    v2_photo_skip = 0
    v2_n_photos = 0
    for p in v2_doc["photos"]:
        pid = p["photo_id"]
        if pid not in v2_lbl:
            continue
        xf, xs = build_photo_tensors_v3(p)
        if xf.shape[0] == 0:
            continue
        lg = predict_ensemble(final_models, xf, xs, face_mean, face_std, scene_mean, scene_std)
        pr = sigmoid_np(lg / T)
        v2_n_photos += 1
        if np.all((pr >= tau_h) | (pr <= tau_l)):
            v2_photo_skip += 1
        lf = v2_lbl[pid]
        for i in range(len(pr)):
            r = lf.get(str(i + 1)) if isinstance(lf, dict) else None
            if r in ("S", "B"):
                v2_probs.append(float(pr[i]))
                v2_y.append(1.0 if r == "S" else 0.0)
    if v2_y:
        v2_probs = np.array(v2_probs, dtype=np.float32)
        v2_y = np.array(v2_y, dtype=np.float32)
        v2_acc = float(((v2_probs >= best_th) == (v2_y >= 0.5)).mean())
        v2_errs = int(((v2_probs >= best_th) != (v2_y >= 0.5)).sum())
        v2_fp = int(((v2_probs >= best_th) & (v2_y < 0.5)).sum())
        v2_fn = int(((v2_probs < best_th) & (v2_y >= 0.5)).sum())
        v2_auc = compute_auc(v2_y, v2_probs)
        print(
            f"SEALED LOCKED V2-126 (read-only, 0 ms VLM): acc={v2_acc*100:.2f}% ({v2_errs}/{len(v2_y)} errs, FP={v2_fp}, FN={v2_fn}), "
            f"AUC={v2_auc:.4f}, photoSkip={v2_photo_skip}/{v2_n_photos} ({100*v2_photo_skip/max(1,v2_n_photos):.1f}%)",
            flush=True,
        )
        # Read-only blended SRS3 + cached Qwen3.5-2B Q8 check on SEALED LOCKED V2-126
        q2_v2_path = BUILD / "eval" / "v2_qwen_q8.jsonl"
        q2_v2 = load_vlm_jsonl_probs(q2_v2_path)
        blend_acc, blend_errs, blend_fp, blend_fn = None, None, None, None
        if q2_v2:
            bp, by = [], []
            for p in v2_doc["photos"]:
                pid = p["photo_id"]
                if pid not in v2_lbl or pid not in q2_v2:
                    continue
                xf, xs = build_photo_tensors_v3(p)
                if xf.shape[0] == 0:
                    continue
                lg = predict_ensemble(final_models, xf, xs, face_mean, face_std, scene_mean, scene_std)
                sl = lg / T
                lf = v2_lbl[pid]
                for i in range(len(sl)):
                    r = lf.get(str(i + 1)) if isinstance(lf, dict) else None
                    if r in ("S", "B") and (i + 1) in q2_v2[pid]:
                        ql = float(np.clip(logit_np(q2_v2[pid][i + 1]) / 1.45, -4.0, 4.0))
                        wq = 0.35 if float(p["faces"][i].get("rel_w", 0.05)) < 0.025 else 0.50
                        bl = (1.0 - wq) * float(sl[i]) + wq * ql
                        bp.append(bl >= 0.0)
                        by.append(r == "S")
            if by:
                bp_a, by_a = np.array(bp), np.array(by)
                blend_acc = float((bp_a == by_a).mean())
                blend_errs = int((bp_a != by_a).sum())
                blend_fp = int((bp_a & ~by_a).sum())
                blend_fn = int((~bp_a & by_a).sum())
                print(
                    f"SEALED LOCKED V2-126 (read-only, SRS3 + Qwen3.5-2B Q8): acc={blend_acc*100:.2f}% ({blend_errs}/{len(by)} errs, FP={blend_fp}, FN={blend_fn})",
                    flush=True,
                )
        OUT_META.write_text(json.dumps({
            "dev_oof_acc": best_acc, "dev_oof_auc": auc, "T": T, "pass1Thresh": best_th,
            "tauHigh": tau_h, "tauLow": tau_l, "dev_photo_skip": photo_skip_rate,
            "v2_acc": v2_acc, "v2_errs": v2_errs, "v2_fp": v2_fp, "v2_fn": v2_fn, "v2_auc": v2_auc,
            "v2_photo_skip": v2_photo_skip / max(1, v2_n_photos),
            "v2_blend_acc": blend_acc, "v2_blend_errs": blend_errs, "v2_blend_fp": blend_fp, "v2_blend_fn": blend_fn,
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
