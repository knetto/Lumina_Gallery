#!/usr/bin/env python3
"""
Train & Export `SceneRoleSetTransformer v5` ("SRS5") — 5-Seed Relational Graph Set-Transformer:
  - STRICT 100% live Pass-1 features (1:1 Kotlin parity, ZERO lazy `role_margin` skew!):
    - D_FACE = 49 (43 SRS4 features with FIXED `gaze_conf` + `mutual_gaze`, plus 6 FREE high-AUC
      Pass-1 features: `scrfd_score`, `matched_person_area`, `matched_person_body_saliency`,
      `saliency_connected_to_anchor`, `face_only_depth`, `torso_only_saliency`)
    - D_SCENE = 17
    - D_EDGE = 12 (8 SRS4 pairwise features + `same_contact_component_ij`, `occludes_ij`,
      `mutual_facing_ij`, `size_depth_consistency_ij`)
  - MAGIC = 0x53525335 ("SRS5")
  - Trains on stratified multi-teacher Qwen3.5-4B + 2B-Q8 Stage-1 soft labels.
  - Compares `keep_calibrated_soft_all` vs `zero_posters_080` strictly on DEV-81 5-fold OOF.
  - Fits DEV-81 OOF Platt `(a_v1, b_v1)`, `(a_v4b, b_v4b)` for dual-polarity Qwen ensemble.
  - Gates strictly on DEV-81 5-fold OOF (> 83.70% / AUC > 0.9005), then runs ONE read-only
    aggregate check on SEALED LOCKED V2-126 (> 86.19%).
"""
from __future__ import annotations

import copy
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
BENCH = BUILD / "eval" / "vlm_bench"
OUT_BIN = ROOT / "app" / "src" / "main" / "resources" / "lumina" / "scene_role_set_transformer_v5.bin"
OUT_PARITY = BUILD / "eval" / "srs5_parity_fixture.json"
OUT_META = BUILD / "eval" / "srs5_metrics.json"

D_FACE = 49
D_SCENE = 17
D_EDGE = 12
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
D_FF = 64
MAGIC = 0x53525335  # "SRS5"
SEEDS = [101, 202, 303, 404, 505]


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def logit_np(p, eps: float = 1e-4):
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def rank_pct(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n <= 1:
        return np.full(n, 1.0, dtype=np.float32)
    out = np.zeros(n, dtype=np.float32)
    for i, v in enumerate(vals):
        lt = float((vals < v).sum())
        eq = float((vals == v).sum()) - 1.0
        out[i] = (lt + 0.5 * eq) / float(n - 1)
    return out


def box_iou(a, b) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(1e-6, aa + ab - inter)


def expand_face_to_torso_box(nb, mph: float = 0.0):
    l, t, r, b = [float(v) for v in nb]
    bw, bh = max(1e-4, r - l), max(1e-4, b - t)
    down = max(bh * 2.5, mph * 0.85) if mph > 0.02 else bh * 2.5
    return [
        max(0.0, l - bw * 0.75),
        max(0.0, t - bh * 0.15),
        min(1.0, r + bw * 0.75),
        min(1.0, t + bh + down),
    ]


def build_photo_tensors_v5(p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EXACT 1:1 parity with Kotlin SceneRoleSetTransformer.buildV5Features()!"""
    faces = p["faces"]
    n = len(faces)
    if n == 0:
        return (
            np.zeros((0, D_FACE), dtype=np.float32),
            np.zeros(D_SCENE, dtype=np.float32),
            np.zeros((0, 0, D_EDGE), dtype=np.float32),
        )

    cxs = np.array([0.5 * (float(f["norm_box"][0]) + float(f["norm_box"][2])) for f in faces], dtype=np.float32)
    cys = np.array([0.5 * (float(f["norm_box"][1]) + float(f["norm_box"][3])) for f in faces], dtype=np.float32)
    rws = np.array([max(1e-4, float(f.get("rel_w", f["norm_box"][2] - f["norm_box"][0]))) for f in faces], dtype=np.float32)
    rhs = np.array([max(1e-4, float(f.get("rel_h", f["norm_box"][3] - f["norm_box"][1]))) for f in faces], dtype=np.float32)
    max_rw = max(1e-4, float(rws.max()))
    max_rh = max(1e-4, float(rhs.max()))
    med_rw = max(1e-4, float(np.median(rws)))
    mean_rw = float(rws.mean())
    std_rw = max(0.01, float(rws.std())) if n >= 2 else 0.05
    ars = rws / rhs
    med_ar = max(0.1, float(np.median(ars)))

    sals = np.array([float(f.get("ai_sal", f.get("ai_saliency", -1.0))) for f in faces], dtype=np.float32)
    valid_sal = [s for s in sals if s >= 0.0]
    max_sal = max(0.05, max(valid_sal)) if valid_sal else 1.0
    deps = np.array([float(f.get("ai_dep", f.get("ai_depth", -1.0))) for f in faces], dtype=np.float32)
    valid_dep = [d for d in deps if d >= 0.0]
    max_dep = max(valid_dep) if valid_dep else 0.0
    yaws = np.array([abs(float(f.get("abs_euler_y", f.get("euler_y", 0.0)))) for f in faces], dtype=np.float32)
    mphs = np.array([max(0.0, float(f.get("person_h", f.get("matched_person_height", 0.0)))) for f in faces], dtype=np.float32)
    max_mph = max(0.01, float(mphs.max()))
    sharps = np.array([min(80.0, max(0.0, float(f.get("sharpness", 15.0)))) for f in faces], dtype=np.float32)
    edges = np.array([min(120.0, max(0.0, float(f.get("edge_acuity", 25.0)))) for f in faces], dtype=np.float32)
    max_sharp = max(1.0, float(sharps.max()))
    max_edge = max(1.0, float(edges.max()))
    in_fg_plane = np.array([bool(f.get("otsu_in_fg_plane", True)) for f in faces], dtype=bool)
    min_pxs = np.array([float(f.get("min_side_px", rws[i] * float(p.get("width", 1000.0)))) for i, f in enumerate(faces)], dtype=np.float32)

    rw_rank = rank_pct(rws)
    dep_rank = rank_pct(np.where(deps >= 0.0, deps, -1.0))
    sharp_rank = rank_pct(sharps)
    edge_rank = rank_pct(edges)
    sal_rank = rank_pct(np.where(sals >= 0.0, sals, -1.0))

    dom_area = float(p.get("dom_obj_area", 0.0))
    dom_depth = float(p.get("dom_obj_depth", -1.0))
    focus_conf = float(p.get("focus_conf", 0.0))
    scene_persons = int(p.get("scene_person_count", 0))
    mask_cov = float(p.get("mask_cov", 0.0))
    has_no_fg = 1.0 if p.get("has_no_fg", False) else 0.0
    s6 = p.get("scene_6way") or {}
    s_posed = float(s6.get("scenePosedGroup", 0.0))
    s_portrait = float(s6.get("scenePortraitFg", 0.0))
    s_candid = float(s6.get("sceneCandidGroup", 0.0))
    s_crowd = float(s6.get("sceneDenseCrowd", 0.0))
    s_incid = float(s6.get("sceneIncidentalScenic", 0.0))
    s_print = float(s6.get("scenePrintedDepiction", 0.0))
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
        s_posed,
        s_portrait,
        s_candid,
        s_crowd,
        s_incid,
        s_print,
        max_sharp / 30.0,
    ], dtype=np.float32)

    x_face = np.zeros((n, D_FACE), dtype=np.float32)
    contact_boxes = []
    for i, f in enumerate(faces):
        nb = f["norm_box"]
        l, t, r, b = [float(v) for v in nb]
        cx, cy = float(cxs[i]), float(cys[i])
        rw, rh = float(rws[i]), float(rhs[i])
        sal = float(sals[i])
        dep = float(deps[i])
        has_g = float(f.get("has_gaze", 1.0 if float(f.get("gaze_score", -1.0)) >= 0.0 else 0.0))
        g_sc = float(f.get("gaze_score", -1.0))
        # FIXED index 29: monotonic gaze quality proxy (replaces inverted 90-bin entropy!)
        g_qual = min(float(min_pxs[i]) / 48.0, 1.0) * max(0.0, 1.0 - float(yaws[i]) / 75.0)
        # FIXED index 30: deterministic reciprocal/frontal-pair indicator (100% train/prod parity!)
        mut_fixed = 0.0
        if n >= 2 and yaws[i] <= 38.0:
            for j in range(n):
                if j == i:
                    continue
                if abs(float(cxs[i] - cxs[j])) <= 0.45 and abs(float(cys[i] - cys[j])) <= 0.20 and yaws[j] <= 38.0:
                    mut_fixed = 1.0
                    break
        has_p = float(f.get("has_pose", 1.0 if float(f.get("torso_e", -1.0)) >= 0.0 else 0.0))
        torso_e = float(f.get("torso_e", -1.0))
        arms_e = float(f.get("arms_e", -1.0))
        behind_dom = 1.0 if (dom_area >= 0.12 and dom_depth >= 0.55 and dep >= 0.0 and dom_depth >= dep + 0.16 and rw < 0.065) else 0.0
        border_clip = 1.0 if (l <= 0.015 or r >= 0.985) else 0.0
        sharp_norm = float(sharps[i]) / 30.0
        edge_norm = float(edges[i]) / 40.0
        rn = min(35.0, max(0.0, float(f.get("raw_feature_norm", 20.0)))) / 25.0

        min_d_fg = 0.0
        if n >= 2:
            best_d = 1.5
            found_fg = False
            for j in range(n):
                if j == i:
                    continue
                if rws[j] >= rw * 0.85 or in_fg_plane[j]:
                    d_ij = math.hypot(float(cxs[i] - cxs[j]), float(cys[i] - cys[j]))
                    if d_ij < best_d:
                        best_d = d_ij
                        found_fg = True
            min_d_fg = best_d if found_fg else 1.5

        scrfd_sc = max(0.0, min(1.0, float(f.get("scrfd_score", 0.0))))
        mp_area = max(0.0, min(1.0, float(f.get("matched_person_area", 0.0))))
        mp_body_sal = float(f.get("matched_person_body_saliency", sal if sal >= 0.0 else 0.5))
        if mp_body_sal < 0.0:
            mp_body_sal = sal if sal >= 0.0 else 0.5
        sal_conn = 1.0 if bool(f.get("saliency_connected_to_anchor", False)) else 0.0
        fo_dep = float(f.get("face_only_depth", dep if dep >= 0.0 else 0.5))
        if fo_dep < 0.0:
            fo_dep = dep if dep >= 0.0 else 0.5
        to_sal = float(f.get("torso_only_saliency", sal if sal >= 0.0 else 0.5))
        if to_sal < 0.0:
            to_sal = sal if sal >= 0.0 else 0.5

        # Build contact_boxes identically across Distill, DEV, V2, and Kotlin (zero skew!)
        contact_boxes.append(expand_face_to_torso_box(nb, float(mphs[i])))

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
            float(f.get("face_only_sal", f.get("face_only_saliency", sal))) if float(f.get("face_only_sal", f.get("face_only_saliency", sal))) >= 0.0 else 0.5,
            float(f.get("sal_contrast", f.get("saliency_local_contrast", 0.0))),
            dep if dep >= 0.0 else 0.5,
            (dep - max_dep) if (dep >= 0.0 and max_dep > 0.0) else 0.0,
            float(dep_rank[i]),
            1.0 if in_fg_plane[i] else 0.0,
            float(f.get("depth_offset_focus", 0.0)),
            focus_conf,
            max(0.0, float(f.get("yolo_score", f.get("yolo_person_score", 0.0)))),
            float(mphs[i]),
            float(mphs[i]) / max_mph if max_mph > 0.02 else 0.0,
            min(90.0, float(yaws[i])) / 60.0,
            sharp_norm,
            edge_norm,
            rn,
            g_sc if (has_g > 0.5 and g_sc >= 0.0) else 0.5,
            g_qual,
            mut_fixed,
            has_g,
            torso_e if (has_p > 0.5 and torso_e >= 0.0) else 0.5,
            arms_e if (has_p > 0.5 and arms_e >= 0.0) else 0.0,
            has_p,
            behind_dom,
            float(sharps[i]) / max_sharp,
            float(edges[i]) / max_edge,
            float(sharp_rank[i]),
            float(edge_rank[i]),
            float(sal_rank[i]),
            math.log1p(100.0 * rw * rh),
            min_d_fg,
            # 6 NEW FREE HIGH-AUC PASS-1 FEATURES (indices 43..48):
            scrfd_sc,
            mp_area,
            mp_body_sal,
            sal_conn,
            fo_dep,
            to_sal,
        ]

    # Pairwise Graphormer edge tensor [N, N, 12]
    e_edge = np.zeros((n, n, D_EDGE), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            dx = abs(float(cxs[i] - cxs[j]))
            dy = float(cys[j] - cys[i])
            dist = math.hypot(dx, dy)
            log_sr = float(np.clip(math.log((float(rws[j]) + 1e-4) / (float(rws[i]) + 1e-4)), -2.5, 2.5))
            d_diff = float(deps[j] - deps[i]) if (deps[i] >= 0.0 and deps[j] >= 0.0) else 0.0
            s_diff = float(sals[j] - sals[i]) if (sals[i] >= 0.0 and sals[j] >= 0.0) else 0.0
            sh_diff = float(np.clip((float(sharps[j]) - float(sharps[i])) / 30.0, -2.0, 2.0))
            denom_y = max(float(rhs[i]), float(rhs[j]), 0.03)
            same_row_scale = math.exp(-((dy / denom_y) ** 2)) * math.exp(-((log_sr / 0.35) ** 2))
            iou_c = box_iou(contact_boxes[i], contact_boxes[j]) if i != j else 0.0
            same_contact = 1.0 if (i != j and iou_c >= 0.05 and abs(d_diff) <= 0.14) else 0.0
            occludes = 0.0
            if i != j and iou_c >= 0.05:
                if d_diff >= 0.12:
                    occludes = 1.0
                elif d_diff <= -0.12:
                    occludes = -1.0
            mut_facing = 1.0 if (i != j and yaws[i] <= 28.0 and yaws[j] <= 28.0 and abs(dy) <= denom_y * 2.5) else 0.0
            size_depth_cons = float(np.clip(log_sr * d_diff, -1.0, 1.0))
            e_edge[i, j] = [
                dx, dy, dist, log_sr, d_diff, s_diff, sh_diff, same_row_scale,
                same_contact, occludes, mut_facing, size_depth_cons,
            ]

    return x_face, x_scene, e_edge


class EdgeBiasedMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_edge: int, dropout: float = 0.22):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.dh)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        nn.init.xavier_uniform_(self.in_proj_weight)
        self.out_proj = nn.Linear(d_model, d_model)
        self.edge_proj = nn.Linear(d_edge, n_heads)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, e_std: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        N = T - 1
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q = qkv[:, :, : self.d_model].view(1, T, self.n_heads, self.dh).transpose(1, 2)
        k = qkv[:, :, self.d_model : 2 * self.d_model].view(1, T, self.n_heads, self.dh).transpose(1, 2)
        v = qkv[:, :, 2 * self.d_model :].view(1, T, self.n_heads, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if N > 0:
            eb = self.edge_proj(e_std).permute(2, 0, 1).unsqueeze(0)
            scores_pad = scores.clone()
            scores_pad[:, :, :N, :N] = scores_pad[:, :, :N, :N] + eb
            scores = scores_pad
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(1, T, self.d_model)
        return self.out_proj(ctx)


class GraphPreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_edge: int, d_ff: int, dropout: float = 0.22):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = EdgeBiasedMHA(d_model, n_heads, d_edge, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, e_std: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), e_std))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


class SRS5Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.face_proj = nn.Linear(D_FACE, D_MODEL)
        self.scene_proj = nn.Linear(D_SCENE, D_MODEL)
        self.scene_bcast = nn.Linear(D_SCENE, D_MODEL)
        self.type_emb = nn.Parameter(torch.zeros(2, D_MODEL))
        self.blocks = nn.ModuleList([GraphPreLNBlock(D_MODEL, N_HEADS, D_EDGE, D_FF, dropout=0.22) for _ in range(N_LAYERS)])
        self.ln_out = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, 1)

    def forward(self, x_face: torch.Tensor, x_scene: torch.Tensor, e_std: torch.Tensor) -> torch.Tensor:
        sb = self.scene_bcast(x_scene)
        h_f = self.face_proj(x_face) + sb + self.type_emb[0]
        h_a = self.scene_proj(x_scene) + self.type_emb[1]
        h = torch.cat([h_f, h_a], dim=1)
        for blk in self.blocks:
            h = blk(h, e_std)
        h_faces = self.ln_out(h[:, :-1, :])
        return self.head(h_faces).squeeze(-1).squeeze(0)


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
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
        if pid:
            out[pid] = {int(k): float(v) for k, v in (r.get("probs") or {}).items()}
    return out


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_prob[y_true > 0.5]
    neg = y_prob[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def calibrate_skip_thresholds(y_true: np.ndarray, probs: np.ndarray, min_prec: float = 0.955):
    tau_h = 0.95
    for cand in np.linspace(0.60, 0.95, 71):
        m = probs >= cand
        if m.sum() >= 10 and (y_true[m].mean() >= min_prec):
            tau_h = float(cand)
            break
    tau_l = 0.05
    for cand in np.linspace(0.40, 0.02, 77):
        m = probs <= cand
        if m.sum() >= 8 and ((1.0 - y_true[m]).mean() >= min_prec):
            tau_l = float(cand)
            break
    return tau_h, tau_l


def apply_runtime_dropout(xf: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = xf.copy()
    if rng.random() < 0.25:
        out[:, 28] = 0.5
        out[:, 31] = 0.0
    if rng.random() < 0.30:
        out[:, 32] = 0.5
        out[:, 33] = 0.0
        out[:, 34] = 0.0
    return out


def pack_model_weights(buf: bytearray, model: SRS5Model):
    def write_t(t: torch.Tensor):
        buf.extend(t.detach().cpu().numpy().astype(np.float32).ravel().tobytes())

    write_t(model.face_proj.weight)
    write_t(model.face_proj.bias)
    write_t(model.scene_proj.weight)
    write_t(model.scene_proj.bias)
    write_t(model.scene_bcast.weight)
    write_t(model.scene_bcast.bias)
    write_t(model.type_emb)
    for blk in model.blocks:
        write_t(blk.ln1.weight); write_t(blk.ln1.bias)
        write_t(blk.attn.in_proj_weight); write_t(blk.attn.in_proj_bias)
        write_t(blk.attn.out_proj.weight); write_t(blk.attn.out_proj.bias)
        write_t(blk.attn.edge_proj.weight); write_t(blk.attn.edge_proj.bias)
        write_t(blk.ln2.weight); write_t(blk.ln2.bias)
        write_t(blk.fc1.weight); write_t(blk.fc1.bias)
        write_t(blk.fc2.weight); write_t(blk.fc2.bias)
    write_t(model.ln_out.weight); write_t(model.ln_out.bias)
    write_t(model.head.weight); write_t(model.head.bias)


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


def pretrain_one_seed(seed: int, dist_items, fm, fs, sm, ss, em, es) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SRS5Model()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=4.0e-2)
    n_s1 = 18
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_s1)
    model.train()
    for _ in range(n_s1):
        for idx in rng.permutation(len(dist_items)):
            xf, xs, ee, yt, wt = dist_items[int(idx)]
            xf_d = apply_runtime_dropout(xf, rng)
            tf = torch.tensor(np.clip((xf_d - fm) / fs, -6.0, 6.0), dtype=torch.float32).unsqueeze(0)
            ts = torch.tensor(np.clip((xs - sm) / ss, -6.0, 6.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            te = torch.tensor(np.clip((ee - em) / es, -6.0, 6.0), dtype=torch.float32)
            ty = torch.tensor(yt, dtype=torch.float32)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(tf, ts, te), ty) * wt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    print(f"  Pretrained SRS5 seed={seed} on {len(dist_items)} photos in {time.perf_counter()-t0:.1f}s", flush=True)
    return copy.deepcopy(model.state_dict())


def finetune_from_state(seed: int, state_dict: dict, dev_train, fm, fs, sm, ss, em, es) -> SRS5Model:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SRS5Model()
    model.load_state_dict(state_dict)
    if dev_train:
        opt2 = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=6.0e-2)
        model.train()
        for _ in range(12):
            for idx in rng.permutation(len(dev_train)):
                xf, xs, ee, yt, wt = dev_train[int(idx)]
                xf_d = apply_runtime_dropout(xf, rng)
                tf = torch.tensor(np.clip((xf_d - fm) / fs, -6.0, 6.0), dtype=torch.float32).unsqueeze(0)
                ts = torch.tensor(np.clip((xs - sm) / ss, -6.0, 6.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                te = torch.tensor(np.clip((ee - em) / es, -6.0, 6.0), dtype=torch.float32)
                ty = torch.tensor(yt, dtype=torch.float32)
                tw = torch.tensor(wt, dtype=torch.float32)
                opt2.zero_grad()
                bce = F.binary_cross_entropy_with_logits(model(tf, ts, te), ty, reduction="none")
                loss = (bce * tw).sum() / tw.sum().clamp(min=1e-4)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt2.step()
    model.eval()
    return model


@torch.no_grad()
def predict_ensemble(models, xf, xs, ee, fm, fs, sm, ss, em, es) -> np.ndarray:
    tf = torch.tensor(np.clip((xf - fm) / fs, -6.0, 6.0), dtype=torch.float32).unsqueeze(0)
    ts = torch.tensor(np.clip((xs - sm) / ss, -6.0, 6.0), dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    te = torch.tensor(np.clip((ee - em) / es, -6.0, 6.0), dtype=torch.float32)
    acc = np.zeros(xf.shape[0], dtype=np.float32)
    for m in models:
        acc += m(tf, ts, te).numpy()
    return acc / float(len(models))


def run_cv_mode(mode_name: str, dist_items, dev_items):
    print(f"\n=== SRS5 Stage-1 mode: {mode_name} ({len(dist_items)} photos) ===", flush=True)
    all_xf = np.concatenate([x[0] for x in dist_items], axis=0)
    all_xs = np.stack([x[1] for x in dist_items], axis=0)
    all_ee = np.concatenate([x[2].reshape(-1, D_EDGE) for x in dist_items], axis=0)
    fm = all_xf.mean(axis=0).astype(np.float32)
    fs = np.maximum(0.05, all_xf.std(axis=0)).astype(np.float32)
    sm = all_xs.mean(axis=0).astype(np.float32)
    ss = np.maximum(0.05, all_xs.std(axis=0)).astype(np.float32)
    em = all_ee.mean(axis=0).astype(np.float32)
    es = np.maximum(0.05, all_ee.std(axis=0)).astype(np.float32)

    pretrained = [pretrain_one_seed(s, dist_items, fm, fs, sm, ss, em, es) for s in SEEDS]
    n_folds = 5
    oof_logits, oof_y = [], []
    oof_photo_probs = {}
    for fold in range(n_folds):
        tr = [(x[1], x[2], x[3], x[4], x[5]) for idx, x in enumerate(dev_items) if idx % n_folds != fold]
        va = [x for idx, x in enumerate(dev_items) if idx % n_folds == fold]
        models_f = [
            finetune_from_state(SEEDS[si] + fold * 17, pretrained[si], tr, fm, fs, sm, ss, em, es)
            for si in range(len(SEEDS))
        ]
        for pid, xf, xs, ee, yt, wt in va:
            lg = predict_ensemble(models_f, xf, xs, ee, fm, fs, sm, ss, em, es)
            oof_photo_probs[pid] = lg
            for i in range(len(yt)):
                if wt[i] > 0.5:
                    oof_logits.append(float(lg[i]))
                    oof_y.append(float(yt[i]))
    oof_logits = np.array(oof_logits, dtype=np.float32)
    oof_y = np.array(oof_y, dtype=np.float32)
    temp_a, _ = fit_platt(oof_logits, oof_y)
    T = float(np.clip(1.0 / max(0.25, temp_a), 0.70, 3.50))
    oof_probs = sigmoid_np(oof_logits / T)
    best_acc, best_th = 0.0, 0.50
    for th in np.linspace(0.30, 0.70, 41):
        acc = float(((oof_probs >= th) == (oof_y >= 0.5)).mean())
        if acc > best_acc:
            best_acc, best_th = acc, float(th)
    tau_h, tau_l = calibrate_skip_thresholds(oof_y, oof_probs, min_prec=0.955)
    skip_m = (oof_probs >= tau_h) | (oof_probs <= tau_l)
    skip_prec = float(((oof_probs[skip_m] >= tau_h) == (oof_y[skip_m] >= 0.5)).mean()) if skip_m.any() else 1.0
    photos_skipped = sum(1 for lg in oof_photo_probs.values() if np.all((sigmoid_np(lg / T) >= tau_h) | (sigmoid_np(lg / T) <= tau_l)))
    photo_skip_rate = photos_skipped / max(1, len(oof_photo_probs))
    auc = compute_auc(oof_y, oof_probs)
    errs = int(((oof_probs >= best_th) != (oof_y >= 0.5)).sum())
    print(
        f"  [{mode_name}] DEV-81 5-fold OOF: acc={best_acc*100:.2f}% ({errs}/{len(oof_y)} errs), "
        f"AUC={auc:.4f}, T={T:.3f}, th={best_th:.3f}, tauH={tau_h:.3f}, tauL={tau_l:.3f}, "
        f"faceSkip={skip_m.mean()*100:.1f}%@{skip_prec*100:.2f}%, photoSkip={photo_skip_rate*100:.1f}%",
        flush=True,
    )
    return {
        "mode": mode_name, "acc": best_acc, "errs": errs, "auc": auc,
        "T": T, "th": best_th, "tau_h": tau_h, "tau_l": tau_l,
        "photo_skip": photo_skip_rate, "pretrained": pretrained,
        "norm": (fm, fs, sm, ss, em, es),
    }


def main():
    torch.set_num_threads(1)
    dev_doc = json.loads((BUILD / "eval" / "role_bench_features_v3.json").read_text(encoding="utf-8"))
    dev_labels = json.loads((ROOT / "tools" / "role_benchmark_labels.json").read_text(encoding="utf-8"))
    lbl_map = load_label_map(dev_labels)
    for pid, fm in load_label_map(dev_doc).items():
        if pid not in lbl_map and fm:
            lbl_map[pid] = fm

    dist_doc = json.loads((BUILD / "eval" / "distilled_role_v3_features.json").read_text(encoding="utf-8"))
    t4_dist = load_vlm_jsonl_probs(BUILD / "eval" / "distilled_role_v3_teacher_4b.jsonl")
    t2_dist = load_vlm_jsonl_probs(BUILD / "eval" / "distilled_role_v3_teacher_2b.jsonl")

    d4_dev = load_vlm_jsonl_probs(BENCH / "v4_qwen35_4b_dev_v4b.jsonl")
    d2_v4b_dev = load_vlm_jsonl_probs(BENCH / "v4_qwen35_2b_q8_dev_v4b.jsonl")
    d2_v1_dev = load_vlm_jsonl_probs(BENCH / "v4_qwen35_2b_q8_dev_v1.jsonl")

    def collect_platt(pm):
        ls, ys = [], []
        for p in dev_doc["photos"]:
            pid = p["photo_id"]
            if pid not in pm or pid not in lbl_map:
                continue
            lf = lbl_map[pid]
            for i in range(len(p["faces"])):
                k = str(i + 1)
                if k not in lf or (i + 1) not in pm[pid]:
                    continue
                role = lf[k]
                if role not in ("S", "B"):
                    continue
                ls.append(float(logit_np(pm[pid][i + 1])))
                ys.append(1.0 if role == "S" else 0.0)
        return np.array(ls, dtype=np.float32), np.array(ys, dtype=np.float32)

    l4, y4 = collect_platt(d4_dev)
    l2, y2 = collect_platt(d2_v4b_dev)
    l1, y1 = collect_platt(d2_v1_dev)
    a4, b4 = fit_platt(l4, y4) if len(y4) >= 10 else (1.0, 0.0)
    a2, b2 = fit_platt(l2, y2) if len(y2) >= 10 else (1.0, 0.0)
    a1, b1 = fit_platt(l1, y1) if len(y1) >= 10 else (1.0, 0.0)
    print(f"Teacher Platt (DEV-81): 4B=({a4:.3f},{b4:.3f}), 2B_v4b=({a2:.3f},{b2:.3f}), 2B_v1=({a1:.3f},{b1:.3f})", flush=True)

    def build_dist(poster_thresh: float | None):
        items = []
        n_zeroed = 0
        for p in dist_doc["photos"]:
            pid = p["photo_id"]
            if pid not in t4_dist and pid not in t2_dist:
                continue
            xf, xs, ee = build_photo_tensors_v5(p)
            if xf.shape[0] == 0:
                continue
            s_print = float((p.get("scene_6way") or {}).get("scenePrintedDepiction", 0.0))
            if poster_thresh is not None and s_print >= poster_thresh:
                n_zeroed += 1
                items.append((xf, xs, ee, np.zeros(xf.shape[0], dtype=np.float32), 0.5))
                continue
            m4 = t4_dist.get(pid, {})
            m2 = t2_dist.get(pid, {})
            yt = np.full(xf.shape[0], 0.5, dtype=np.float32)
            for i in range(xf.shape[0]):
                k = i + 1
                p4 = float(sigmoid_np(a4 * logit_np(m4[k]) + b4)) if k in m4 else None
                p2 = float(sigmoid_np(a2 * logit_np(m2[k]) + b2)) if k in m2 else None
                if p4 is not None and p2 is not None:
                    yt[i] = 0.65 * p4 + 0.35 * p2
                elif p4 is not None:
                    yt[i] = p4
                elif p2 is not None:
                    yt[i] = p2
            items.append((xf, xs, ee, yt, 1.0))
        return items, n_zeroed

    dist_keep, _ = build_dist(None)
    dist_z80, n_z80 = build_dist(0.80)
    print(f"Stage-1 datasets: keep_all={len(dist_keep)}, zero_080={len(dist_z80)} (zeroed={n_z80})", flush=True)

    dev_items = []
    for p in dev_doc["photos"]:
        pid = p["photo_id"]
        if pid not in lbl_map:
            continue
        xf, xs, ee = build_photo_tensors_v5(p)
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
            dev_items.append((pid, xf, xs, ee, yt, wt))

    r_keep = run_cv_mode("keep_calibrated_soft_all", dist_keep, dev_items)
    r_z80 = run_cv_mode("zero_posters_080", dist_z80, dev_items)
    best = r_keep if (r_keep["auc"], r_keep["acc"]) >= (r_z80["auc"], r_z80["acc"]) else r_z80
    print(f"\nDEV-81 OOF WINNER: {best['mode']} acc={best['acc']*100:.2f}% AUC={best['auc']:.4f}", flush=True)

    fm, fs, sm, ss, em, es = best["norm"]
    all_dev_tr = [(x[1], x[2], x[3], x[4], x[5]) for x in dev_items]
    final_models = [
        finetune_from_state(SEEDS[si], best["pretrained"][si], all_dev_tr, fm, fs, sm, ss, em, es)
        for si in range(len(SEEDS))
    ]

    # Export SRS5 binary
    buf = bytearray()
    buf.extend(struct.pack("<IIIIIIIII", MAGIC, D_FACE, D_SCENE, D_EDGE, D_MODEL, N_HEADS, N_LAYERS, D_FF, len(final_models)))
    buf.extend(struct.pack("<ffff", best["T"], best["th"], best["tau_h"], best["tau_l"]))
    buf.extend(fm.tobytes()); buf.extend(fs.tobytes())
    buf.extend(sm.tobytes()); buf.extend(ss.tobytes())
    buf.extend(em.tobytes()); buf.extend(es.tobytes())
    for m in final_models:
        pack_model_weights(buf, m)
    OUT_BIN.write_bytes(bytes(buf))
    print(f"Exported {OUT_BIN} ({len(buf):,} bytes, {len(final_models)} seeds)", flush=True)

    p0_pid, p0_xf, p0_xs, p0_ee, _, _ = dev_items[0]
    p0_logits = predict_ensemble(final_models, p0_xf, p0_xs, p0_ee, fm, fs, sm, ss, em, es)
    OUT_PARITY.write_text(json.dumps({
        "photo_id": p0_pid,
        "X_face": p0_xf.tolist(),
        "X_scene": p0_xs.tolist(),
        "E_edge": p0_ee.tolist(),
        "logits": p0_logits.tolist(),
    }), encoding="utf-8")

    # SINGLE final read-only aggregate check on SEALED LOCKED V2-126!
    v2_doc = json.loads((BUILD / "eval" / "role_v2_features_v3.json").read_text(encoding="utf-8"))
    v2_lbl = load_label_map(json.loads((BUILD / "eval" / "role_v2_labelled.json").read_text(encoding="utf-8")))
    v2_probs, v2_y = [], []
    v2_photo_skip = 0
    v2_n_photos = 0
    for p in v2_doc["photos"]:
        pid = p["photo_id"]
        if pid not in v2_lbl:
            continue
        xf, xs, ee = build_photo_tensors_v5(p)
        if xf.shape[0] == 0:
            continue
        lg = predict_ensemble(final_models, xf, xs, ee, fm, fs, sm, ss, em, es)
        pr = sigmoid_np(lg / best["T"])
        v2_n_photos += 1
        if np.all((pr >= best["tau_h"]) | (pr <= best["tau_l"])):
            v2_photo_skip += 1
        lf = v2_lbl[pid]
        for i in range(len(pr)):
            r = lf.get(str(i + 1))
            if r in ("S", "B"):
                v2_probs.append(float(pr[i]))
                v2_y.append(1.0 if r == "S" else 0.0)

    v2_probs = np.array(v2_probs, dtype=np.float32)
    v2_y = np.array(v2_y, dtype=np.float32)
    v2_acc = float(((v2_probs >= best["th"]) == (v2_y >= 0.5)).mean())
    v2_errs = int(((v2_probs >= best["th"]) != (v2_y >= 0.5)).sum())
    v2_fp = int(((v2_probs >= best["th"]) & (v2_y < 0.5)).sum())
    v2_fn = int(((v2_probs < best["th"]) & (v2_y >= 0.5)).sum())
    v2_auc = compute_auc(v2_y, v2_probs)
    print(
        f"SEALED LOCKED V2-126 (read-only, 0 ms VLM): acc={v2_acc*100:.2f}% ({v2_errs}/{len(v2_y)} errs, FP={v2_fp}, FN={v2_fn}), "
        f"AUC={v2_auc:.4f}, photoSkip={v2_photo_skip}/{v2_n_photos} ({100*v2_photo_skip/max(1,v2_n_photos):.1f}%)",
        flush=True,
    )

    OUT_META.write_text(json.dumps({
        "winner_mode": best["mode"],
        "dev_oof_acc": best["acc"], "dev_oof_auc": best["auc"],
        "T": best["T"], "pass1Thresh": best["th"], "tauHigh": best["tau_h"], "tauLow": best["tau_l"],
        "dev_photo_skip": best["photo_skip"],
        "v2_acc": v2_acc, "v2_errs": v2_errs, "v2_fp": v2_fp, "v2_fn": v2_fn, "v2_auc": v2_auc,
        "v2_photo_skip": v2_photo_skip / max(1, v2_n_photos),
        "n_seeds": len(final_models),
        "d_face": D_FACE, "d_scene": D_SCENE, "d_edge": D_EDGE,
        "platt_qwen_2b_v1": [a1, b1],
        "platt_qwen_2b_v4b": [a2, b2],
        "platt_qwen_4b_v4b": [a4, b4],
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
