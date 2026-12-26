#!/usr/bin/env python3
"""
Stratified Qwen3.5-4B-Q4_0 Stage-1 Distillation Completer:
  Fills ALL 17 uncovered categories in `build/eval/distilled_role_v3_teacher_4b.jsonl`
  so every single WIDER/COCO/border-clipped category has balanced 4B teacher coverage
  (~12-15 new photos per uncovered category -> ~380-410 total 4B rows).
  Always stops `llama-server.exe` cleanly in `try/finally`.
"""
from __future__ import annotations

import base64
import json
import random
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r"c:\Users\corne\Documents\Custom_gallery_app")
BUILD = ROOT / "build"
BENCH = BUILD / "eval" / "vlm_bench"
OUT_SAMPLES = BUILD / "eval" / "distilled_role_v3_samples.json"
OUT_T4B = BUILD / "eval" / "distilled_role_v3_teacher_4b.jsonl"

sys.path.insert(0, str((ROOT / "tools").resolve()))
sys.path.insert(0, str(BENCH.resolve()))
import ablate_qwen as aq
import test_qwen_optimized as tqo
from build_distilled_role_dataset_v3 import (
    build_role_grammar,
    build_v4b_compact_prompt,
    load_photo_image,
)

PER_CAT_TARGET = 13


def main():
    photos = json.loads(OUT_SAMPLES.read_text(encoding="utf-8"))
    done_ids = set()
    if OUT_T4B.exists():
        for line in OUT_T4B.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["photo_id"])

    by_cat = defaultdict(list)
    done_by_cat = Counter()
    for p in photos:
        cat = p["category"]
        if p["photo_id"] in done_ids:
            done_by_cat[cat] += 1
        else:
            by_cat[cat].append(p)

    rng = random.Random(20261227)
    todo = []
    for cat in sorted(by_cat.keys()):
        need = max(0, PER_CAT_TARGET - done_by_cat.get(cat, 0))
        if need <= 0:
            continue
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        picked = pool[:need]
        todo.extend(picked)
        print(f"  {cat:<28} have={done_by_cat.get(cat,0):2d} pick={len(picked):2d}", flush=True)

    print(f"Total stratified 4B todo: {len(todo)} (cached: {len(done_ids)})", flush=True)
    if not todo:
        print("Already covered all categories!")
        return

    m4 = tqo.MODELS_DIR / "qwen35_4b"
    proc, log, load_s = tqo.start_server(m4 / "Qwen3.5-4B-Q4_0.gguf", m4 / "mmproj-F16.gguf", "distill4b_strat")
    print(f"[distill4b_strat] Server ready in {load_s:.1f}s", flush=True)
    t0 = time.perf_counter()
    consec_err = 0
    try:
        with (
            zipfile.ZipFile(BUILD / "WIDER_val.zip") as wz,
            zipfile.ZipFile(BUILD / "coco-val.zip") as cz,
            open(OUT_T4B, "a", encoding="utf-8") as out_f,
        ):
            for i, p in enumerate(todo):
                if proc.poll() is not None:
                    try:
                        log.close()
                    except Exception:
                        pass
                    proc, log, _ = tqo.start_server(m4 / "Qwen3.5-4B-Q4_0.gguf", m4 / "mmproj-F16.gguf", "distill4b_strat")
                img = load_photo_image(p, wz, cz)
                nf = len(p["faces"])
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
                    print(f"[distill4b_strat] ERR {p['photo_id']} (nf={nf}): {exc}", flush=True)
                    if consec_err >= 3:
                        try:
                            proc.terminate()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                        consec_err = 0
                if (i + 1) % 20 == 0 or (i + 1) == len(todo):
                    dt = time.perf_counter() - t0
                    rate = (i + 1) / max(1e-3, dt)
                    eta = (len(todo) - i - 1) / max(1e-3, rate)
                    print(f"[distill4b_strat] {i + 1}/{len(todo)} ({rate:.2f} img/s, elapsed={dt:.0f}s, eta={eta:.0f}s)", flush=True)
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
    print("[distill4b_strat] DONE, llama-server cleanly stopped.", flush=True)


if __name__ == "__main__":
    main()
