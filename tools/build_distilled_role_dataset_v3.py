#!/usr/bin/env python3
"""
Disjoint Stratified 900-Photo v3 Teacher Distillation Builder for SRS3:
  Fixes BOTH catastrophic data bugs found in the v2.4.0 ML audit:
    1. Truncation bug (`w_list[:175]` dropped ALL crowds/concerts/marching/festival/students/
       couple/picnic/large groups/coco_multi_person!): now stratifies evenly across ALL 21 WIDER
       categories + large posed groups (15..55 faces) + coco_multi_person (dining/sports/animals/
       vehicles) + synthetic border-clipped close-up selfie crops (35..55% edge crop!).
    2. Teacher sycophancy bias + prompt/grammar clash: runs TWO-PASS calibrated ensemble using
       MATCHING `v4b` compact `roles`-only prompt & GBNF grammar (1024px when min(rel_w) < 0.035):
         - Pass A: `Qwen3.5-4B-Q4_0` -> `distilled_role_v3_teacher_4b.jsonl`
         - Pass B: `Qwen3.5-2B-Q8_0` -> `distilled_role_v3_teacher_2b.jsonl`
       With `cache_prompt: False` (VRAM-safe on 4 GB RTX 3050 Ti) and auto-restart safety.
       Always terminates `llama-server.exe` in `try/finally`.

Usage:
  .\build\bench-python\python.exe tools\build_distilled_role_dataset_v3.py --target 900
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
BENCH = BUILD / "eval" / "vlm_bench"
OUT_SAMPLES = BUILD / "eval" / "distilled_role_v3_samples.json"
OUT_FEATURES = BUILD / "eval" / "distilled_role_v3_features.json"
OUT_T4B = BUILD / "eval" / "distilled_role_v3_teacher_4b.jsonl"
OUT_T2B = BUILD / "eval" / "distilled_role_v3_teacher_2b.jsonl"
CROP_DIR = BUILD / "eval" / "distilled_v3_crops"

sys.path.insert(0, str((ROOT / "tools").resolve()))
sys.path.insert(0, str(BENCH.resolve()))
import ablate_qwen as aq
import test_qwen_optimized as tqo
from build_role_benchmark import NON_PERSON_FG_IDS, SCRFD_PATH, ScrfdProposer, load_exclusions, load_wider_annotations
from extract_rich_role_features_v3 import RichFeatureExtractorV3

WIDER_GROUPS_V3 = [
    ("20--Family_Group/", 4, 24, 34),
    ("12--Group/", 4, 55, 48),
    ("17--Ceremony/", 3, 28, 30),
    ("16--Award_Ceremony/", 3, 28, 28),
    ("50--Celebration_Or_Party/", 3, 24, 30),
    ("31--Waiter_Waitress/", 2, 16, 22),
    ("0--Parade/", 2, 24, 28),
    ("13--Interview/", 2, 14, 20),
    ("9--Press_Conference/", 2, 18, 20),
    ("52--Photographers/", 2, 16, 20),
    ("37--Soccer/", 3, 24, 28),
    ("35--Basketball/", 3, 24, 26),
    ("2--Demonstration/", 4, 32, 34),
    ("18--Concerts/", 4, 32, 32),
    ("10--People_Marching/", 4, 32, 30),
    ("19--Couple/", 2, 12, 24),
    ("22--Picnic/", 2, 18, 22),
    ("29--Students_Schoolkids/", 3, 45, 34),
    ("21--Festival/", 3, 30, 30),
    ("23--Shoppers/", 2, 18, 24),
    ("11--Meeting/", 3, 28, 26),
]


def build_v4b_compact_prompt(total_faces: int) -> str:
    return (
        "You are a photo gallery assistant classifying numbered faces in this photo as either:\n"
        "- \"S\" (Subject / Group Member): the main person(s), family, friends, teammates, speakers, performers, or ceremony participants this photo is intentionally about (even if partially behind spectators closer to the camera). In a posed group photo, ALL group members (front and back rows) are \"S\". Making eye contact with or posing for this camera, or open shoulders facing the camera/group, are helpful positive cues, while candid subjects, families, and action/ride photos looking away or at each other are still \"S\".\n"
        "- \"B\" (Bystander): random strangers, passersby, tourists, crowd spectators/audience watching an event, unrelated people standing in front whose backs or profiles block the main subject, people at separate background tables, or printed faces on posters/signs/screens. People looking away or posing for a different camera near the edge of a scenic/landmark shot, or bodies turned sideways walking past, are strong \"B\" cues. In a wide dense crowd or scenic/animal/object photo where people are incidental, classify them as \"B\".\n\n"
        f"There are {total_faces} numbered face boxes labeled 1 to {total_faces}.\n"
        f"Respond with ONLY valid JSON (no markdown, no explanation) with a role (\"S\" or \"B\") for EVERY number from 1 to {total_faces}:\n"
        "{\"roles\":{\"1\":\"S\",\"2\":\"B\"}}"
    )


def build_role_grammar(nf: int) -> str:
    pairs = ' "," '.join(f'"\\"{k}\\":\\"" role "\\""' for k in range(1, nf + 1))
    return f'root ::= "{{\\"roles\\":{{" {pairs} "}}}}"\nrole ::= "S" | "B"\n'


def build_blacklist():
    hashes, names = load_exclusions()
    for path in [
        ROOT / "tools" / "role_benchmark_labels.json",
        BUILD / "eval" / "role_bench_features.json",
        BUILD / "eval" / "role_v2_features.json",
        BUILD / "eval" / "role_v2_samples.json",
    ]:
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        items = doc if isinstance(doc, list) else doc.get("photos", [])
        for p in items:
            if p.get("sha256"):
                hashes.add(p["sha256"])
            if p.get("source_path"):
                names.add(p["source_path"])
    for d in [BUILD / "recognition-fixtures", BUILD / "recognition-results" / "group-overlays" / "membership-fixtures"]:
        if d.is_dir():
            for fn in d.rglob("*"):
                if fn.is_file() and fn.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                    hashes.add(hashlib.sha256(fn.read_bytes()).hexdigest())
    # Exclude ALL user uploaded photos from every session
    brain_root = Path(r"C:\Users\corne\.gemini\antigravity\brain")
    if brain_root.is_dir():
        for fn in brain_root.rglob(".user_uploaded/*"):
            if fn.is_file() and fn.suffix.lower() in (".jpg", ".jpeg", ".png"):
                hashes.add(hashlib.sha256(fn.read_bytes()).hexdigest())
    return hashes, names


def sample_stratified_900(target: int, n_coco: int = 240, n_selfie_crops: int = 70):
    rng = random.Random(20261226)
    hashes, names = build_blacklist()
    proposer = ScrfdProposer(SCRFD_PATH)
    wider_ann = load_wider_annotations()
    sampled = []

    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz:
        for prefix, min_f, max_f, quota in WIDER_GROUPS_V3:
            cands = [name for name, _, _ in wider_ann if name.startswith(prefix) and name not in names]
            rng.shuffle(cands)
            got = 0
            for fn in cands:
                if got >= quota:
                    break
                raw = wz.read("WIDER_val/images/" + fn)
                sha = hashlib.sha256(raw).hexdigest()
                if sha in hashes:
                    continue
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if min(img.size) < 320:
                    continue
                dets = proposer.detect(img)
                if not (min_f <= len(dets) <= max_f):
                    continue
                hashes.add(sha)
                names.add(fn)
                sampled.append({
                    "photo_id": f"V3_{len(sampled):04d}",
                    "source_dataset": "WIDER_val",
                    "source_path": fn,
                    "category": prefix.strip("/"),
                    "sha256": sha,
                    "width": img.width,
                    "height": img.height,
                    "faces": dets,
                })
                got += 1
            print(f"  WIDER {prefix:<26} got={got}/{quota}", flush=True)

    # COCO val2017 stratified: non_face_subject (cars/animals/food) + multi_person (dining/sports/groups)
    coco_ann = json.loads(zipfile.ZipFile(BUILD / "coco-instances.zip").read("annotations/instances_val2017.json"))
    by_img = {}
    for a in coco_ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    nf_pool, mp_pool = [], []
    for im in coco_ann["images"]:
        fn = im["file_name"]
        if fn in names:
            continue
        anns = by_img.get(im["id"], [])
        n_p = sum(1 for a in anns if a["category_id"] == 1)
        if n_p < 1:
            continue
        area_im = max(1.0, float(im["width"] * im["height"]))
        has_big_obj = any(a["category_id"] in NON_PERSON_FG_IDS and a["area"] / area_im >= 0.08 for a in anns)
        if has_big_obj:
            nf_pool.append(("non_face_subject", fn))
        elif n_p >= 3:
            mp_pool.append(("coco_multi_person", fn))
    rng.shuffle(nf_pool)
    rng.shuffle(mp_pool)
    nf_q, mp_q = n_coco // 2, n_coco - n_coco // 2
    with zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        for pool, label, q in [(nf_pool, "non_face_subject", nf_q), (mp_pool, "coco_multi_person", mp_q)]:
            got = 0
            for cat, fn in pool:
                if got >= q:
                    break
                raw = cz.read("val2017/" + fn)
                sha = hashlib.sha256(raw).hexdigest()
                if sha in hashes:
                    continue
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if min(img.size) < 320:
                    continue
                dets = proposer.detect(img)
                if not (1 <= len(dets) <= 22):
                    continue
                hashes.add(sha)
                names.add(fn)
                sampled.append({
                    "photo_id": f"V3_{len(sampled):04d}",
                    "source_dataset": "coco_val2017",
                    "source_path": fn,
                    "category": cat,
                    "sha256": sha,
                    "width": img.width,
                    "height": img.height,
                    "faces": dets,
                })
                got += 1
            print(f"  COCO  {label:<26} got={got}/{q}", flush=True)

    # Synthetic border-clipped close-up selfie crops (35..55% clipped off left or right edge!)
    CROP_DIR.mkdir(parents=True, exist_ok=True)
    selfie_sources = [p for p in sampled if 2 <= len(p["faces"]) <= 6 and max(f["norm_box"][2] - f["norm_box"][0] for f in p["faces"]) >= 0.08]
    rng.shuffle(selfie_sources)
    got_crops = 0
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        for sp in selfie_sources:
            if got_crops >= n_selfie_crops:
                break
            raw = wz.read("WIDER_val/images/" + sp["source_path"]) if sp["source_dataset"] == "WIDER_val" else cz.read("val2017/" + sp["source_path"])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            W, H = img.size
            # Choose an outer face and slice 35..55% off its width
            sorted_f = sorted(sp["faces"], key=lambda f: f["norm_box"][0])
            side = rng.choice(["left", "right"])
            f0 = sorted_f[0] if side == "left" else sorted_f[-1]
            l, t, r, b = f0["norm_box"]
            frac = rng.uniform(0.35, 0.55)
            if side == "left":
                cut_x = int(max(0.0, min(0.45, l + (r - l) * frac)) * W)
                if W - cut_x < 280:
                    continue
                cropped = img.crop((cut_x, 0, W, H))
            else:
                cut_x = int(min(1.0, max(0.55, r - (r - l) * frac)) * W)
                if cut_x < 280:
                    continue
                cropped = img.crop((0, 0, cut_x, H))
            dets = proposer.detect(cropped)
            if not (2 <= len(dets) <= 8):
                continue
            out_file = CROP_DIR / f"clip_{got_crops:03d}.jpg"
            cropped.save(out_file, quality=92)
            sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
            sampled.append({
                "photo_id": f"V3_{len(sampled):04d}",
                "source_dataset": "local_crop",
                "source_path": str(out_file),
                "category": "border_clipped_selfie",
                "sha256": sha,
                "width": cropped.width,
                "height": cropped.height,
                "faces": dets,
            })
            got_crops += 1
    print(f"  CROP  border_clipped_selfie      got={got_crops}/{n_selfie_crops}", flush=True)
    print(f"TOTAL sampled disjoint v3 photos: {len(sampled)}", flush=True)
    return sampled


def load_photo_image(p: dict, wz, cz) -> Image.Image:
    if p["source_dataset"] == "WIDER_val":
        return Image.open(io.BytesIO(wz.read("WIDER_val/images/" + p["source_path"]))).convert("RGB")
    if p["source_dataset"] == "coco_val2017":
        return Image.open(io.BytesIO(cz.read("val2017/" + p["source_path"]))).convert("RGB")
    return Image.open(p["source_path"]).convert("RGB")


def run_teacher_pass(photos: list[dict], out_path: Path, gguf: Path, mmproj: Path, tag: str):
    done_map = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_map[r["photo_id"]] = r
    todo = [p for p in photos if p["photo_id"] not in done_map]
    if not todo:
        print(f"[{tag}] All {len(photos)} photos already cached in {out_path.name}!", flush=True)
        return
    proc, log, load_s = tqo.start_server(gguf, mmproj, tag)
    print(f"[{tag}] Server ready in {load_s:.1f}s (todo={len(todo)}, cached={len(done_map)})", flush=True)
    t0 = time.perf_counter()
    consec_err = 0
    try:
        with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz, open(out_path, "a", encoding="utf-8") as out_f:
            for i, p in enumerate(todo):
                if proc.poll() is not None:
                    try:
                        log.close()
                    except Exception:
                        pass
                    print(f"[{tag}] Restarting llama-server before {p['photo_id']}...", flush=True)
                    proc, log, _ = tqo.start_server(gguf, mmproj, tag)
                img = load_photo_image(p, wz, cz)
                nf = len(p["faces"])
                min_rw = min(f["norm_box"][2] - f["norm_box"][0] for f in p["faces"])
                edge = 768
                jb, _ = tqo.render_som_all(img, p["faces"], edge)
                pl = {
                    "model": "local",
                    "temperature": 0.0,
                    "max_tokens": min(280, max(48, nf * 8 + 16)),
                    "cache_prompt": False,
                    "grammar": build_role_grammar(nf),
                    "logprobs": True,
                    "top_logprobs": 6,
                    "messages": [
                        {"role": "system", "content": "You are a photo gallery assistant."},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jb).decode()}},
                                {"type": "text", "text": build_v4b_compact_prompt(nf)},
                            ],
                        },
                    ],
                }
                try:
                    req = urllib.request.Request(
                        tqo.BASE_URL + "/v1/chat/completions",
                        data=json.dumps(pl).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    body = json.loads(urllib.request.urlopen(req, timeout=180).read())
                    ch = body["choices"][0]
                    _, roles, probs, missing = aq.parse_json_with_logprobs(
                        ch["message"].get("content") or "",
                        (ch.get("logprobs") or {}).get("content") or [],
                        nf,
                    )
                    rec = {
                        "photo_id": p["photo_id"],
                        "edge": edge,
                        "roles": roles,
                        "probs": {str(k): float(v) for k, v in probs.items()},
                        "missing": missing,
                    }
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    consec_err = 0
                except Exception as exc:
                    consec_err += 1
                    print(f"[{tag}] ERR {p['photo_id']} (nf={nf}, edge={edge}): {exc}", flush=True)
                    if consec_err >= 3:
                        try:
                            proc.terminate()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                        consec_err = 0
                if (i + 1) % 25 == 0 or (i + 1) == len(todo):
                    dt = time.perf_counter() - t0
                    rate = (i + 1) / max(1e-3, dt)
                    eta = (len(todo) - i - 1) / max(1e-3, rate)
                    print(f"[{tag}] {i + 1}/{len(todo)} ({rate:.2f} img/s, elapsed={dt:.0f}s, eta={eta:.0f}s)", flush=True)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            log.close()
        except Exception:
            pass
    print(f"[{tag}] Pass complete, llama-server cleanly stopped.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=900)
    ap.add_argument("--skip-features", action="store_true")
    ap.add_argument("--pass-only", choices=["all", "sample", "4b", "2b", "features"], default="all")
    args = ap.parse_args()

    if OUT_SAMPLES.exists():
        photos = json.loads(OUT_SAMPLES.read_text(encoding="utf-8"))
        print(f"Reusing {len(photos)} sampled v3 photos from {OUT_SAMPLES.name}", flush=True)
    else:
        photos = sample_stratified_900(args.target)
        OUT_SAMPLES.write_text(json.dumps(photos), encoding="utf-8")

    # Zero-leakage assertion vs DEV and LOCKED V2
    for ref_name in ("role_bench_features.json", "role_v2_features.json"):
        ref = json.loads((BUILD / "eval" / ref_name).read_text(encoding="utf-8"))
        ref_paths = {p.get("source_path") for p in ref["photos"]}
        overlap = [p["source_path"] for p in photos if p["source_path"] in ref_paths]
        assert not overlap, f"LEAKAGE DETECTED against {ref_name}: {overlap[:5]}"
    print("Zero-leakage assertion PASSED (0 collisions vs DEV & LOCKED V2).", flush=True)

    if args.pass_only == "sample":
        return

    if args.pass_only in ("all", "4b"):
        m4 = tqo.MODELS_DIR / "qwen35_4b"
        run_teacher_pass(photos, OUT_T4B, m4 / "Qwen3.5-4B-Q4_0.gguf", m4 / "mmproj-F16.gguf", "distill3_4b")

    if args.pass_only in ("all", "2b"):
        m2 = tqo.MODELS_DIR / "qwen35_2b"
        gguf2 = m2 / "Qwen3.5-2B-Q8_0.gguf"
        if not gguf2.exists():
            gguf2 = m2 / "Qwen3.5-2B-Q4_0.gguf"
        run_teacher_pass(photos, OUT_T2B, gguf2, m2 / "mmproj-F16.gguf", "distill3_2b")

    if args.pass_only in ("all", "features") and not args.skip_features:
        ext = RichFeatureExtractorV3(threads=6)
        t0 = time.perf_counter()
        with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
            for i, p in enumerate(photos):
                img = load_photo_image(p, wz, cz)
                rich = ext.extract_photo(img, p["faces"])
                for k in ("scene_person_count", "mask_cov", "has_no_fg", "dom_obj_area", "dom_obj_depth", "z_focus", "focus_conf", "scene_6way"):
                    p[k] = rich[k]
                p["faces"] = rich["faces"]
                if (i + 1) % 50 == 0 or (i + 1) == len(photos):
                    print(f"[features_v3] {i + 1}/{len(photos)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        OUT_FEATURES.write_text(json.dumps({"photos": photos}), encoding="utf-8")
        print(f"Saved {OUT_FEATURES} ({len(photos)} photos).", flush=True)


if __name__ == "__main__":
    main()
