#!/usr/bin/env python3
"""
Strict ZERO-LEAKAGE VLM Teacher Distillation Dataset Builder for SceneRoleSetTransformer v2 (`SRS2`):
  1. Builds an airtight SHA-256 + source_path exclusion blacklist covering EVERY photo in:
       - `build/eval/role_bench_features.json` (DEV)
       - `build/eval/role_v2_features.json` (LOCKED V2 — NEVER touched!)
       - `tools/role_benchmark_labels.json`
       - `build/recognition-fixtures/`
  2. Samples diverse multi-person & hard-bystander photos from:
       - `build/WIDER_val.zip` (groups, candids, crowds, ceremonies, sports, everyday)
       - `build/coco-val.zip` (cars/vehicles/exhibits/animals/food with spectators, dining, sports)
       - `build/selfiebench.zip` (if available; close/edge-clipped selfies)
  3. Runs `SCRFD-10G` face detection, extracts exact 32-dim Cluster 1+2 rich features via
     `RichFeatureExtractor`, and labels every face with calibrated soft `P_teacher(Subject)`
     logprobs from local `Qwen3.5-4B-Q4_0.gguf` + `mmproj-F16.gguf` (always terminating
     `llama-server.exe` in `try/finally`!).

Writes:
  - `build/eval/distilled_role_v2_teacher.jsonl` (resumable cache!)
  - `build/eval/distilled_role_v2_features.json`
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
OUT_TEACHER = BUILD / "eval" / "distilled_role_v2_teacher.jsonl"
OUT_FEATURES = BUILD / "eval" / "distilled_role_v2_features.json"

sys.path.insert(0, str((ROOT / "tools").resolve()))
sys.path.insert(0, str(BENCH.resolve()))
import ablate_qwen as aq
import run_vlm_bench as rvb
import test_qwen_optimized as tqo
from build_role_benchmark import NON_PERSON_FG_IDS, SCRFD_PATH, ScrfdProposer, load_exclusions, load_wider_annotations
from extract_rich_role_features_v2 import RichFeatureExtractor

WIDER_GROUPS = [
    ("20--Family_Group/", 4, 18),
    ("12--Group/", 4, 22),
    ("17--Ceremony/", 3, 18),
    ("16--Award_Ceremony/", 3, 18),
    ("50--Celebration_Or_Party/", 3, 16),
    ("31--Waiter_Waitress/", 2, 14),
    ("0--Parade/", 2, 16),
    ("13--Interview/", 2, 12),
    ("9--Press_Conference/", 2, 14),
    ("52--Photographers/", 2, 14),
    ("37--Soccer/", 3, 16),
    ("35--Basketball/", 3, 16),
    ("2--Demonstration/", 5, 22),
    ("18--Concerts/", 4, 22),
    ("10--People_Marching/", 5, 22),
    ("19--Couple/", 2, 10),
    ("22--Picnic/", 2, 14),
    ("29--Students_Schoolkids/", 3, 18),
    ("21--Festival/", 3, 18),
    ("23--Shoppers/", 2, 14),
    ("11--Meeting/", 3, 16),
]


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
    # Also hash every recognition fixture image if present
    fix_dir = BUILD / "recognition-fixtures"
    if fix_dir.is_dir():
        for fn in fix_dir.rglob("*"):
            if fn.is_file() and fn.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                hashes.add(hashlib.sha256(fn.read_bytes()).hexdigest())
                names.add(fn.name)
    return hashes, names


def sample_disjoint_photos(n_wider: int, n_coco: int, seed: int = 20261225):
    rng = random.Random(seed)
    hashes, names = build_blacklist()
    proposer = ScrfdProposer(SCRFD_PATH)
    records = load_wider_annotations()
    sampled = []

    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz:
        per_cat = max(1, (n_wider + len(WIDER_GROUPS) - 1) // len(WIDER_GROUPS))
        total_w = 0
        for prefix, lo, hi in WIDER_GROUPS:
            pool = [name for name, _, _ in records if name.startswith(prefix) and name not in names]
            rng.shuffle(pool)
            got = 0
            for name in pool:
                if total_w >= n_wider:
                    break
                raw = wz.read("WIDER_val/images/" + name)
                sha = hashlib.sha256(raw).hexdigest()
                if sha in hashes:
                    continue
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                if min(img.size) < 320:
                    continue
                dets = proposer.detect(img)
                if not (lo <= len(dets) <= hi):
                    continue
                hashes.add(sha)
                names.add(name)
                sampled.append({
                    "photo_id": f"D{len(sampled):04d}",
                    "source_dataset": "WIDER_val",
                    "source_path": name,
                    "category": prefix.strip("/").split("--")[-1].lower(),
                    "sha256": sha,
                    "width": img.width,
                    "height": img.height,
                    "faces": dets,
                })
                got += 1
                total_w += 1
                if got >= per_cat:
                    break
        print(f"Sampled WIDER disjoint: {total_w}", flush=True)

    with zipfile.ZipFile(BUILD / "coco-instances.zip") as ci:
        coco = json.loads(ci.read("annotations/instances_val2017.json"))
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    coco_pool = []
    for info in coco["images"]:
        fn = info["file_name"]
        if fn in names:
            continue
        area = info["width"] * info["height"]
        anns = anns_by_img.get(info["id"], [])
        has_person = any(a["category_id"] == 1 for a in anns)
        has_fg_obj = any(not a.get("iscrowd") and a["category_id"] in NON_PERSON_FG_IDS and a["area"] >= 0.08 * area for a in anns)
        if has_person and has_fg_obj:
            coco_pool.append(("non_face_subject", fn))
        elif sum(1 for a in anns if a["category_id"] == 1 and not a.get("iscrowd")) >= 2:
            coco_pool.append(("coco_multi_person", fn))
    rng.shuffle(coco_pool)
    with zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        total_c = 0
        # Prioritize ~75% non-face foreground object scenes (cars, animals, cakes, boats + spectators!)
        nf_pool = [x for x in coco_pool if x[0] == "non_face_subject"]
        mp_pool = [x for x in coco_pool if x[0] == "coco_multi_person"]
        ordered_coco = nf_pool[: int(n_coco * 1.6)] + mp_pool[: int(n_coco * 1.2)]
        for cat, fn in ordered_coco:
            if total_c >= n_coco:
                break
            raw = cz.read("val2017/" + fn)
            sha = hashlib.sha256(raw).hexdigest()
            if sha in hashes:
                continue
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if min(img.size) < 320:
                continue
            dets = proposer.detect(img)
            if not (1 <= len(dets) <= 16):
                continue
            hashes.add(sha)
            names.add(fn)
            sampled.append({
                "photo_id": f"D{len(sampled):04d}",
                "source_dataset": "coco_val2017",
                "source_path": fn,
                "category": cat,
                "sha256": sha,
                "width": img.width,
                "height": img.height,
                "faces": dets,
            })
            total_c += 1
        print(f"Sampled COCO disjoint: {total_c}", flush=True)

    return sampled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-wider", type=int, default=320)
    ap.add_argument("--n-coco", type=int, default=260)
    ap.add_argument("--max-teacher", type=int, default=350)
    ap.add_argument("--skip-teacher", action="store_true")
    args = ap.parse_args()

    # Load or sample disjoint photo list (deterministic so runs are resumable!)
    list_path = BUILD / "eval" / "distilled_role_v2_samples.json"
    if list_path.exists():
        photos = json.loads(list_path.read_text(encoding="utf-8"))
        print(f"Reusing {len(photos)} sampled photos from {list_path}", flush=True)
    else:
        photos = sample_disjoint_photos(args.n_wider, args.n_coco)
        list_path.write_text(json.dumps(photos), encoding="utf-8")

    # Sanity-assert ZERO collision against DEV / V2!
    for ref_name in ("role_bench_features.json", "role_v2_features.json"):
        ref = json.loads((BUILD / "eval" / ref_name).read_text(encoding="utf-8"))
        ref_paths = {p.get("source_path") for p in ref["photos"]}
        overlap = [p["source_path"] for p in photos if p["source_path"] in ref_paths]
        assert not overlap, f"LEAKAGE DETECTED against {ref_name}: {overlap[:5]}"
    print("Zero-leakage assertion PASSED (0 collisions vs DEV & LOCKED V2).", flush=True)

    # Phase A: Qwen3.5-4B teacher soft labels (resumable JSONL!)
    teacher_map = {}
    if OUT_TEACHER.exists():
        for line in OUT_TEACHER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                teacher_map[r["photo_id"]] = r
    # Balance WIDER + COCO evenly inside the capped teacher budget
    if args.max_teacher and len(photos) > args.max_teacher:
        w_list = [p for p in photos if p["source_dataset"] == "WIDER_val"]
        c_list = [p for p in photos if p["source_dataset"] != "WIDER_val"]
        half = args.max_teacher // 2
        keep_ids = {p["photo_id"] for p in (w_list[:half] + c_list[: args.max_teacher - half])}
        # Always retain already-labeled teacher photos
        keep_ids.update(teacher_map.keys())
        todo_teacher = [p for p in photos if p["photo_id"] in keep_ids and p["photo_id"] not in teacher_map]
    else:
        todo_teacher = [p for p in photos if p["photo_id"] not in teacher_map]

    def build_role_grammar(nf: int) -> str:
        pairs = ' "," '.join(f'"\\"{k}\\":\\"" role "\\""' for k in range(1, nf + 1))
        return f'root ::= "{{\\"roles\\":{{" {pairs} "}}}}"\nrole ::= "S" | "B"\n'

    if todo_teacher and not args.skip_teacher:
        m_dir = tqo.MODELS_DIR / "qwen35_4b"
        proc, log, load_s = tqo.start_server(m_dir / "Qwen3.5-4B-Q4_0.gguf", m_dir / "mmproj-F16.gguf", "distill4b")
        print(f"Qwen3.5-4B teacher server booted in {load_s:.1f}s (todo={len(todo_teacher)}, cached={len(teacher_map)})", flush=True)
        consecutive_errs = 0
        try:
            t0 = time.perf_counter()
            with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz, open(OUT_TEACHER, "a", encoding="utf-8") as out_f:
                for i, p in enumerate(todo_teacher):
                    # Auto-restart server cleanly if it ever crashed (e.g. VRAM spike on huge image)
                    if proc.poll() is not None:
                        try:
                            log.close()
                        except Exception:
                            pass
                        print(f"  Restarting llama-server before {p['photo_id']}...", flush=True)
                        proc, log, _ = tqo.start_server(m_dir / "Qwen3.5-4B-Q4_0.gguf", m_dir / "mmproj-F16.gguf", "distill4b")
                    raw = wz.read("WIDER_val/images/" + p["source_path"]) if p["source_dataset"] == "WIDER_val" else cz.read("val2017/" + p["source_path"])
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    nf = len(p["faces"])
                    jb, num = tqo.render_som_all(img, p["faces"], 640 if nf <= 8 else 768)
                    pl = {
                        "model": "local",
                        "temperature": 0.0,
                        "max_tokens": min(256, max(48, nf * 8 + 20)),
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
                                    {"type": "text", "text": rvb.build_prompt(nf, 1)},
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
                            "roles": roles,
                            "probs": probs,
                            "missing": missing,
                            "num_to_face_idx": {str(n): f["idx"] for n, f in num},
                        }
                        out_f.write(json.dumps(rec) + "\n")
                        out_f.flush()
                        teacher_map[p["photo_id"]] = rec
                        consecutive_errs = 0
                    except Exception as e:
                        consecutive_errs += 1
                        print(f"  WARN {p['photo_id']} teacher error ({consecutive_errs}): {e}", flush=True)
                        if consecutive_errs >= 3:
                            print("  Stopping early after 3 consecutive errors to preserve progress.", flush=True)
                            break
                    if (i + 1) % 25 == 0 or i + 1 == len(todo_teacher):
                        dt = time.perf_counter() - t0
                        rate = (i + 1) / max(1e-3, dt)
                        eta = (len(todo_teacher) - i - 1) / max(1e-3, rate)
                        print(f"  teacher {i + 1}/{len(todo_teacher)} (total={len(teacher_map)}, {rate:.2f} img/s, ETA {eta/60:.1f}m)", flush=True)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                log.close()
            except Exception:
                pass

    # Phase B: Extract exact 32-dim Cluster 1+2 rich features for every teacher-labeled photo
    print(f"Extracting rich v2 features for {len(teacher_map)} teacher-labeled photos...", flush=True)
    ext = RichFeatureExtractor(threads=min(8, os.cpu_count() or 4))
    out_photos = []
    t0 = time.perf_counter()
    with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz, zipfile.ZipFile(BUILD / "coco-val.zip") as cz:
        for i, p in enumerate(photos):
            tr = teacher_map.get(p["photo_id"])
            if not tr:
                continue
            raw = wz.read("WIDER_val/images/" + p["source_path"]) if p["source_dataset"] == "WIDER_val" else cz.read("val2017/" + p["source_path"])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            rich = ext.extract_photo(img, p["faces"])
            # Attach soft teacher probability P_teacher(Subject) per face
            prob_by_idx = {}
            for num_s, f_idx in tr["num_to_face_idx"].items():
                if num_s in tr["probs"]:
                    prob_by_idx[int(f_idx)] = float(tr["probs"][num_s])
                elif num_s in tr["roles"]:
                    prob_by_idx[int(f_idx)] = 0.92 if tr["roles"][num_s] == "S" else 0.08
            for f in rich["faces"]:
                f["teacher_prob"] = prob_by_idx.get(int(f["idx"]), -1.0)
            rec = dict(p)
            rec.update(rich)
            out_photos.append(rec)
            if (i + 1) % 40 == 0 or i + 1 == len(photos):
                print(f"  features {len(out_photos)}/{len(teacher_map)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    OUT_FEATURES.write_text(json.dumps({"photos": out_photos}), encoding="utf-8")
    print(f"Wrote {OUT_FEATURES} ({len(out_photos)} photos)", flush=True)


if __name__ == "__main__":
    main()
