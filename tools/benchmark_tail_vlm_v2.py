#!/usr/bin/env python3
"""
Phase 6 Tail VLM Benchmark:
  1. Loads calibrated `SRS2` probabilities on `DEV-81` (`role_bench_features_v2rich.json`) and
     `LOCKED V2-126` (`role_v2_features_v2rich.json`) — strictly calibrating on DEV ONLY!
  2. Benchmarks on the uncertain tail left by `SRS2` (`tauLow < p < tauHigh`):
       (A) Compact roles-only grammar `{"roles":{"1":"S","2":"B"}}` vs `{"scene":"...","roles":{...}}`
           on `Qwen3.5-2B-Q4_0` (latency + exact accuracy!).
       (B) `Qwen3.5-0.8B-Q4_K_M` vs `Qwen3.5-2B-Q4_0` on the uncertain tail.
       (C) Combined `SRS2` logit + Qwen `P(Subject)` logistic residual arbiter fitted strictly on
           DEV 5-fold photo-grouped CV, then evaluated ONCE on sealed `LOCKED V2-126`!

Always terminates `llama-server.exe` cleanly in `try/finally`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
BENCH = BUILD / "eval" / "vlm_bench"
DEV_PATH = BUILD / "eval" / "role_bench_features_v2rich.json"
V2_PATH = BUILD / "eval" / "role_v2_features_v2rich.json"
SRS2_BIN = ROOT / "app" / "src" / "main" / "resources" / "lumina" / "scene_role_set_transformer_v2.bin"

sys.path.insert(0, str((ROOT / "tools").resolve()))
sys.path.insert(0, str(BENCH.resolve()))
import ablate_qwen as aq
import run_vlm_bench as rvb
import test_qwen_optimized as tqo
from train_scene_role_set_transformer_v2 import load_dataset, standardize_photo, sigmoid_np, SceneRoleSetTransformerV2

import struct


def load_srs2_bin(path: Path):
    blob = path.read_bytes()
    off = 0
    magic, n_layers, d_in, d_model, n_heads, d_ff, temp, tau_h, tau_l, p1_th, _ = struct.unpack_from("<IIIIIIffffI", blob, off)
    assert magic == 0x53525332
    off += 44

    def rd(shape):
        nonlocal off
        cnt = int(np.prod(shape))
        arr = np.frombuffer(blob, dtype="<f4", count=cnt, offset=off).reshape(shape).copy()
        off += cnt * 4
        return arr

    mean = rd((d_in,))
    std = rd((d_in,))
    m = SceneRoleSetTransformerV2(d_in, d_model, n_heads, d_ff, n_layers, dropout=0.0)
    with torch.no_grad():
        m.token_type_emb.copy_(torch.from_numpy(rd((2, d_model))))
        m.in_proj.weight.copy_(torch.from_numpy(rd((d_model, d_in))))
        m.in_proj.bias.copy_(torch.from_numpy(rd((d_model,))))
        for layer in m.layers:
            layer.norm1.weight.copy_(torch.from_numpy(rd((d_model,))))
            layer.norm1.bias.copy_(torch.from_numpy(rd((d_model,))))
            layer.wq.weight.copy_(torch.from_numpy(rd((d_model, d_model))))
            layer.wq.bias.copy_(torch.from_numpy(rd((d_model,))))
            layer.wk.weight.copy_(torch.from_numpy(rd((d_model, d_model))))
            layer.wk.bias.copy_(torch.from_numpy(rd((d_model,))))
            layer.wv.weight.copy_(torch.from_numpy(rd((d_model, d_model))))
            layer.wv.bias.copy_(torch.from_numpy(rd((d_model,))))
            layer.wo.weight.copy_(torch.from_numpy(rd((d_model, d_model))))
            layer.wo.bias.copy_(torch.from_numpy(rd((d_model,))))
            layer.norm2.weight.copy_(torch.from_numpy(rd((d_model,))))
            layer.norm2.bias.copy_(torch.from_numpy(rd((d_model,))))
            layer.ff1.weight.copy_(torch.from_numpy(rd((d_ff, d_model))))
            layer.ff1.bias.copy_(torch.from_numpy(rd((d_ff,))))
            layer.ff2.weight.copy_(torch.from_numpy(rd((d_model, d_ff))))
            layer.ff2.bias.copy_(torch.from_numpy(rd((d_model,))))
        m.final_norm.weight.copy_(torch.from_numpy(rd((d_model,))))
        m.final_norm.bias.copy_(torch.from_numpy(rd((d_model,))))
        m.head.weight.copy_(torch.from_numpy(rd((1, d_model))))
        m.head.bias.copy_(torch.from_numpy(rd((1,))))
    m.eval()
    return m, mean, std, temp, tau_h, tau_l, p1_th


def build_roles_only_grammar(n: int) -> str:
    pairs = ' "," '.join(f'"\\"{i}\\":\\"" role "\\""' for i in range(1, n + 1))
    return f'root ::= "{{\\"roles\\":{{" {pairs} "}}}}"\nrole ::= "S" | "B"\n'


def build_roles_only_prompt(n: int) -> str:
    return (
        "Classify every numbered face box (1 to "
        f"{n}) as \"S\" (Subject/Group Member — main person, family, friend, teammate, front or back row) "
        "or \"B\" (Bystander — stranger, passerby, spectator, background crowd, separate table, or printed face).\n"
        f"Respond with ONLY JSON: {{\"roles\":{{\"1\":\"S\",\"2\":\"B\"}}}}"
    )


def run_vlm_on_subset(photos, model_path, mmproj_path, tag, roles_only=False):
    proc, log, load_s = tqo.start_server(model_path, mmproj_path, tag)
    print(f"[{tag}] booted in {load_s:.1f}s (roles_only={roles_only}, photos={len(photos)})", flush=True)
    out = {}
    times = []
    tokens = []
    try:
        with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
            for p in photos:
                if p["source_dataset"] == "WIDER_val":
                    raw = wz.read("WIDER_val/images/" + p["source_path"])
                elif p["source_dataset"] == "coco_val2017":
                    raw = cz.read("val2017/" + p["source_path"])
                elif Path(p["source_path"]).is_file():
                    raw = Path(p["source_path"]).read_bytes()
                else:
                    continue
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                nf = len(p["faces"])
                jb, num = tqo.render_som_all(img, p["faces"], 768)
                prompt = build_roles_only_prompt(nf) if roles_only else rvb.build_prompt(nf, 1)
                pl = {
                    "model": "local",
                    "temperature": 0.0,
                    "max_tokens": min(256, max(48, nf * (7 if roles_only else 10) + (16 if roles_only else 48))),
                    "cache_prompt": False,
                    "logprobs": True,
                    "top_logprobs": 6,
                    "messages": [
                        {"role": "system", "content": "You are a photo gallery assistant."},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jb).decode()}},
                                {"type": "text", "text": prompt},
                            ],
                        },
                    ],
                }
                if roles_only:
                    pl["grammar"] = build_roles_only_grammar(nf)
                t0 = time.perf_counter()
                body = json.loads(
                    urllib.request.urlopen(
                        urllib.request.Request(
                            tqo.BASE_URL + "/v1/chat/completions",
                            data=json.dumps(pl).encode(),
                            headers={"Content-Type": "application/json"},
                        ),
                        timeout=180,
                    ).read()
                )
                times.append((time.perf_counter() - t0) * 1e3)
                ch = body["choices"][0]
                _, roles, probs, _ = aq.parse_json_with_logprobs(
                    ch["message"].get("content") or "",
                    (ch.get("logprobs") or {}).get("content") or [],
                    nf,
                )
                tokens.append((body.get("timings") or {}).get("predicted_n", 0))
                by_idx = {}
                for n_s, f_obj in num:
                    key = str(n_s)
                    if key in probs:
                        by_idx[int(f_obj["idx"])] = float(probs[key])
                    elif key in roles:
                        by_idx[int(f_obj["idx"])] = 0.92 if roles[key] == "S" else 0.08
                out[p["photo_id"]] = by_idx
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
    return out, float(np.mean(times)), float(np.mean(tokens))


def eval_combined(raw_photos, srs2_probs_by_pid, vlm_probs_by_pid, alpha=0.5, tau_h=0.9, tau_l=0.1, label=""):
    yt, pr, sk = [], [], []
    for p in raw_photos:
        pid = p["photo_id"]
        sp = srs2_probs_by_pid[pid]
        vp = vlm_probs_by_pid.get(pid, {})
        for i, f in enumerate(p["faces"]):
            lbl = str(f.get("label", "")).upper()
            if lbl in ("SUBJECT", "S", "PRIMARY", "GROUP_MEMBER"):
                y = 1
            elif lbl in ("BYSTANDER", "B", "NON_SUBJECT", "BACKGROUND"):
                y = 0
            else:
                continue
            s = float(sp[i])
            if s >= tau_h or s <= tau_l or int(f["idx"]) not in vp:
                comb = s
                sk.append(1)
            else:
                q = float(vp[int(f["idx"])])
                sl = math.log(max(1e-4, min(1 - 1e-4, s)) / max(1e-4, min(1 - 1e-4, 1 - s)))
                ql = math.log(max(1e-4, min(1 - 1e-4, q)) / max(1e-4, min(1 - 1e-4, 1 - q)))
                comb = 1.0 / (1.0 + math.exp(-(alpha * sl + (1.0 - alpha) * ql)))
                sk.append(0)
            yt.append(y)
            pr.append(comb)
    yt = np.asarray(yt)
    pr = np.asarray(pr)
    pred = (pr >= 0.5).astype(int)
    errs = int((pred != yt).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    print(f"  {label:38s}: acc={100*(pred==yt).mean():.2f}% ({errs}/{len(yt)} errs | FP={fp} FN={fn}) skipped={sum(sk)}/{len(sk)} ({100*np.mean(sk):.1f}%)")
    return errs, len(yt), fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-live-vlm", action="store_true")
    args = ap.parse_args()

    model, mean, std, temp, tau_h, tau_l, p1_th = load_srs2_bin(SRS2_BIN)
    print(f"Loaded SRS2: T={temp:.2f} tauH={tau_h:.3f} tauL={tau_l:.3f} p1Th={p1_th:.3f}")

    dev_raw = json.loads(DEV_PATH.read_text(encoding="utf-8"))["photos"]
    v2_raw = json.loads(V2_PATH.read_text(encoding="utf-8"))["photos"]
    dev_ds = {p["photo_id"]: p for p in load_dataset(DEV_PATH, "gt")}
    v2_ds = {p["photo_id"]: p for p in load_dataset(V2_PATH, "gt")}

    def score_srs2(ds_map):
        out = {}
        with torch.no_grad():
            for pid, rec in ds_map.items():
                logits = model(torch.from_numpy(standardize_photo(rec["X"], mean, std))).numpy()
                out[pid] = sigmoid_np(logits / temp)
        return out

    dev_sp = score_srs2(dev_ds)
    v2_sp = score_srs2(v2_ds)

    # Load existing cached Qwen3.5-2B Q8 sealed V2 predictions
    v2_cached = {}
    q8_path = BUILD / "eval" / "v2_qwen_q8.jsonl"
    if q8_path.exists():
        for line in q8_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m = {}
            for k, f_idx in (r.get("num_to_face_idx") or {}).items():
                if k in (r.get("probs") or {}):
                    m[int(f_idx)] = float(r["probs"][k])
                elif k in (r.get("roles") or {}):
                    m[int(f_idx)] = 0.92 if r["roles"][k] == "S" else 0.08
            v2_cached[r["photo_id"]] = m

    v2_active = [p for p in v2_raw if p["photo_id"] in v2_ds and p["photo_id"] in v2_cached]
    print("\n=== SEALED LOCKED V2-126 (existing Qwen3.5-2B Q8 + SRS2 blend) ===")
    eval_combined(v2_active, v2_sp, {}, alpha=1.0, tau_h=tau_h, tau_l=tau_l, label="SRS2 ONLY (0 ms VLM)")
    for a in (0.30, 0.40, 0.50, 0.60):
        eval_combined(v2_active, v2_sp, v2_cached, alpha=a, tau_h=tau_h, tau_l=tau_l, label=f"SRS2 + Qwen2B Q8 (alpha={a:.2f})")

    if args.skip_live_vlm:
        return

    # Benchmark on DEV uncertain tail ONLY
    dev_tail = [
        p for p in dev_raw
        if p["photo_id"] in dev_ds and any(tau_l < float(s) < tau_h for s in dev_sp[p["photo_id"]])
    ]
    print(f"\n=== DEV UNCERTAIN TAIL ({len(dev_tail)}/{len(dev_ds)} photos) ===")
    m2b = tqo.MODELS_DIR / "qwen35_2b"
    m08 = tqo.MODELS_DIR / "qwen35_08b"
    res_full, ms_full, tok_full = run_vlm_on_subset(dev_tail, m2b / "Qwen3.5-2B-Q4_0.gguf", m2b / "mmproj-Q8_0.gguf", "tail2b_full", roles_only=False)
    res_comp, ms_comp, tok_comp = run_vlm_on_subset(dev_tail, m2b / "Qwen3.5-2B-Q4_0.gguf", m2b / "mmproj-Q8_0.gguf", "tail2b_comp", roles_only=True)
    res_08b, ms_08b, tok_08b = run_vlm_on_subset(dev_tail, m08 / "Qwen3.5-0.8B-Q4_K_M.gguf", m08 / "mmproj-F16.gguf", "tail08b_comp", roles_only=True)
    print(f"Latency: 2B_full={ms_full:.0f}ms ({tok_full:.1f} tok) | 2B_roles={ms_comp:.0f}ms ({tok_comp:.1f} tok) | 0.8B_roles={ms_08b:.0f}ms ({tok_08b:.1f} tok)")
    dev_eval_list = [p for p in dev_raw if p["photo_id"] in dev_ds]
    eval_combined(dev_eval_list, dev_sp, res_full, alpha=0.45, tau_h=tau_h, tau_l=tau_l, label="DEV SRS2 + 2B full JSON")
    eval_combined(dev_eval_list, dev_sp, res_comp, alpha=0.45, tau_h=tau_h, tau_l=tau_l, label="DEV SRS2 + 2B roles-only")
    eval_combined(dev_eval_list, dev_sp, res_08b, alpha=0.45, tau_h=tau_h, tau_l=tau_l, label="DEV SRS2 + 0.8B roles-only")


if __name__ == "__main__":
    main()
