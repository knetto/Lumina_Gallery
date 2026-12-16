"""DEV-only ablation + one-shot V2 evaluation for Qwen3.5-2B Set-of-Mark upgrades.

Protocol:
  1. Explore and select winning upgrades strictly on DEV (role_bench_features.json, 81 public photos).
  2. Freeze Kotlin code BEFORE running --v2 (role_v2_features.json, 126 public photos) once.
  3. Always terminate llama-server in try/finally.
"""
import argparse
import base64
import io
import json
import math
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "build" / "eval" / "vlm_bench"))

import test_qwen_optimized as tqo
import ablate_qwen as aq
import role_arbiter as ra

BUILD = ROOT / "build"
EVAL = BUILD / "eval"
MODELS_DIR = EVAL / "vlm_bench" / "models" / "qwen35_2b"


def build_user_prompt(total_faces: int) -> str:
    return (
        "You are a photo gallery assistant classifying numbered faces in this photo as either:\n"
        "- \"S\" (Subject / Group Member): the main person(s), family, friends, teammates, speakers, performers, or ceremony participants this photo is about. In a group photo, ALL members of the group (front and back rows) are \"S\".\n"
        "- \"B\" (Bystander): random strangers, passersby, tourists, background crowd/spectators, people at separate background tables, or printed faces on posters/signs/screens. If this is a wide dense crowd or a scenic/animal/object photo where small people are incidental, classify them as \"B\".\n\n"
        f"There are {total_faces} numbered face boxes labeled 1 to {total_faces}.\n"
        "Respond with ONLY valid JSON (no markdown, no explanation) with a brief scene description (max 8 words) and a role (\"S\" or \"B\") for EVERY number from 1 to "
        f"{total_faces}:\n"
        "{\"scene\":\"...\",\"roles\":{\"1\":\"S\",\"2\":\"B\"}}"
    )


def build_role_grammar(total_faces: int) -> str:
    roles_parts = [f' "\\"{i}\\":\\"" role "\\""' for i in range(1, total_faces + 1)]
    roles_expr = ' ","'.join(roles_parts)
    return (
        'root ::= "{\\"scene\\":\\"" scene "\\",\\"roles\\":{" ' + roles_expr + ' "}}"\n'
        'scene ::= [^"\\\\\\r\\n]{1,60}\n'
        'role ::= "S" | "B"\n'
    )


def render_som_custom(img: Image.Image, faces: list, max_edge: int = 768, outward_pad_small: bool = False):
    if not outward_pad_small:
        return tqo.render_som_all(img, faces, max_edge=max_edge)
    W, H = img.size
    scale = min(1.0, max_edge / float(max(W, H)))
    nw, nh = max(1, round(W * scale)), max(1, round(H * scale))
    canvas = img.resize((nw, nh), Image.Resampling.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = tqo.load_font(12 if len(faces) >= 10 else 14)
    placed_badges = []

    def overlaps(a, b):
        return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])

    numbered = []
    for idx, f in enumerate(faces):
        num = idx + 1
        numbered.append((num, f))
        l, t, r, b = f["norm_box"]
        raw_x0 = l * nw
        raw_y0 = t * nh
        raw_x1 = r * nw
        raw_y1 = b * nh
        box_w = raw_x1 - raw_x0
        is_small = box_w < 34.0
        pad = 2.0 if is_small else 0.0
        x0 = max(1, min(nw - 3, int(round(raw_x0 - pad))))
        y0 = max(1, min(nh - 3, int(round(raw_y0 - pad))))
        x1 = max(x0 + 2, min(nw - 1, int(round(raw_x1 + pad))))
        y1 = max(y0 + 2, min(nh - 1, int(round(raw_y1 + pad))))
        color = tqo.PALETTE[idx % len(tqo.PALETTE)]
        halo_w = 1
        box_w_stroke = 1 if box_w < 26.0 else 2
        draw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(0, 0, 0), width=halo_w)
        draw.rectangle([x0, y0, x1, y1], outline=color, width=box_w_stroke)
        label = str(num)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bw, bh = tw + 6, th + 2
        chosen = None
        for cx, cy in [
            (x0, y0 - bh - 1),
            (x0, y1 + 2),
            (x1 - bw, y0 - bh - 1),
            (x1 - bw, y1 + 2),
            (x0 - bw - 1, y0),
            (x1 + 2, y0),
        ]:
            cx = max(0, min(nw - bw, cx))
            cy = max(0, min(nh - bh, cy))
            rect = (cx, cy, cx + bw, cy + bh)
            if not any(overlaps(rect, pb) for pb in placed_badges):
                chosen = rect
                break
        if chosen is None:
            cx = max(0, min(nw - bw, x0))
            cy = max(0, min(nh - bh, y0 - bh - 1 if y0 >= bh + 1 else y1 + 2))
            chosen = (cx, cy, cx + bw, cy + bh)
        placed_badges.append(chosen)
        draw.rectangle(chosen, fill=color, outline=(0, 0, 0), width=1)
        lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        fg = (0, 0, 0) if lum > 155 else (255, 255, 255)
        draw.text((chosen[0] + 3 - tb[0], chosen[1] + 1 - tb[1]), label, fill=fg, font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=88)
    return buf.getvalue(), numbered


def load_image(photo: dict, wider: zipfile.ZipFile, coco: zipfile.ZipFile) -> Image.Image:
    ds, sp = photo["source_dataset"], photo["source_path"]
    if ds == "WIDER_val":
        return Image.open(io.BytesIO(wider.read("WIDER_val/images/" + sp))).convert("RGB")
    return Image.open(io.BytesIO(coco.read("val2017/" + sp))).convert("RGB")


def query_llama(
    img: Image.Image,
    faces: list,
    use_grammar: bool,
    text_first: bool,
    outward_pad_small: bool,
):
    jpeg_bytes, numbered = render_som_custom(img, faces, max_edge=768, outward_pad_small=outward_pad_small)
    n = len(faces)
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    img_part = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
    txt_part = {"type": "text", "text": build_user_prompt(n)}
    content_parts = [txt_part, img_part] if text_first else [img_part, txt_part]
    payload = {
        "model": "local",
        "temperature": 0.0,
        "max_tokens": min(320, max(96, n * 10 + 48)),
        "cache_prompt": True,
        "logprobs": True,
        "top_logprobs": 6,
        "messages": [
            {"role": "system", "content": "You are a photo gallery assistant."},
            {"role": "user", "content": content_parts},
        ],
    }
    if use_grammar:
        payload["grammar"] = build_role_grammar(n)
    req = urllib.request.Request(
        f"{tqo.BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.load(resp)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    choice = body["choices"][0]
    content = choice["message"].get("content") or ""
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    scene, roles, probs, missing = aq.parse_json_with_logprobs(content, lp_content, n)
    both_lp_count = 0
    for entry in lp_content:
        tok = (entry.get("token") or "").strip().strip('"').upper()
        if tok in ("S", "B"):
            tops = {tp.get("token", "").strip().strip('"').upper() for tp in (entry.get("top_logprobs") or [])}
            if "S" in tops and "B" in tops:
                both_lp_count += 1
    return {
        "wall_ms": wall_ms,
        "content": content,
        "roles": roles,
        "probs": probs,
        "missing": missing,
        "both_lp_count": both_lp_count,
        "num_to_face_idx": {str(num): f["idx"] for num, f in numbered},
        "timings": body.get("timings") or {},
    }


def eval_variant(dataset_test: bool, replies_by_pid: dict, small23_secondlook: bool = False):
    stem = "role_v2" if dataset_test else "role_bench"
    photos = json.loads((EVAL / f"{stem}_features.json").read_text(encoding="utf8"))["photos"]
    if dataset_test:
        labels = json.loads((EVAL / "role_v2_labels_consensus.json").read_text())
        base_rows = ra.records("replay_v2_aux.jsonl")
    else:
        base_rows = sum((ra.records("replay_before_" + s + ".jsonl") for s in ("dev", "holdout", "aux")), [])
    base = {(r["photo_id"], r["face_idx"]): r for r in base_rows}

    eval_rows = []
    calls = 0
    total_wall = 0.0
    total_missing = 0
    for p in photos:
        if p["source_dataset"] == "user_upload":
            continue
        pid = p["photo_id"]
        fs = p["faces"]
        initial = [base[pid, f["idx"]] for f in fs]
        uncertain = [tqo.classify_face_gate(p, f, r) == "UNCERTAIN" for f, r in zip(fs, initial)]
        kept = [int(r["pred_primary"]) for r in initial]
        small = [0.028 <= f["rel_w"] < 0.095 for f in fs]
        scene = p["scene_person_count"]
        normal = (len(fs) >= 2 or p["has_no_fg"] or scene >= 2) and any(
            u and (not k or f["ai_saliency"] < 0.35) for u, k, f in zip(uncertain, kept, fs)
        )
        max_rel_w = max((f["rel_w"] for f in fs), default=0.0)
        extra = [
            (
                (scene >= 4 or sum(small) >= 2)
                or (small23_secondlook and scene in (2, 3) and max_rel_w >= 0.095 and f["rel_w"] <= max_rel_w * 0.72)
            )
            and s and k and not (normal and u)
            for f, s, k, u in zip(fs, small, kept, uncertain)
        ]
        ask = bool(normal or any(extra))
        reply = replies_by_pid.get(pid)
        probs = {}
        if ask and reply is not None:
            calls += 1
            total_wall += reply["wall_ms"]
            total_missing += len(reply["missing"])
            probs = {i: reply["probs"].get(num) for num, i in reply["num_to_face_idx"].items()}
        for i, f in enumerate(fs):
            idx = f["idx"]
            y = {"S": 1, "B": 0}.get(labels[pid][idx]) if dataset_test else {
                "GROUP_MEMBER": 1, "SUBJECT": 1, "BYSTANDER": 0
            }.get(f["label"])
            q = probs.get(idx)
            k = kept[i]
            active = bool(ask and (uncertain[i] or extra[i]) and q is not None)
            pred = k
            if active:
                pred = int(q > (0.15 if extra[i] else 0.50)) if k else int(q >= 0.70)
            eval_rows.append({"y": y, "pred": pred})
    m = ra.metrics(eval_rows, [r["pred"] for r in eval_rows])
    return m, calls, total_missing, total_wall


def run_bench_pass(
    tag: str,
    photos: list,
    asked_pids: set,
    mmproj_name: str,
    use_grammar: bool,
    text_first: bool,
    outward_pad_small: bool,
):
    cache_path = EVAL / f"qwen_exp_{tag}.jsonl"
    cached = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[r["photo_id"]] = r

    todo = [p for p in photos if p["photo_id"] in asked_pids and p["photo_id"] not in cached]
    if todo:
        proc, log_file, load_s = tqo.start_server(
            MODELS_DIR / "Qwen3.5-2B-Q4_0.gguf",
            MODELS_DIR / mmproj_name,
            f"exp_{tag}",
        )
        print(f"[{tag}] started llama-server ({mmproj_name}) in {load_s:.1f}s for {len(todo)} photos...", flush=True)
        try:
            with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wider, \
                 zipfile.ZipFile(BUILD / "coco-val.zip") as coco, \
                 cache_path.open("a", encoding="utf8") as out_f:
                for idx, p in enumerate(todo):
                    pid = p["photo_id"]
                    img = load_image(p, wider, coco)
                    res = query_llama(
                        img, p["faces"],
                        use_grammar=use_grammar,
                        text_first=text_first,
                        outward_pad_small=outward_pad_small,
                    )
                    row = {
                        "photo_id": pid,
                        "wall_ms": round(res["wall_ms"], 1),
                        "roles": res["roles"],
                        "probs": {k: round(v, 5) for k, v in res["probs"].items()},
                        "missing": res["missing"],
                        "both_lp_count": res["both_lp_count"],
                        "num_to_face_idx": res["num_to_face_idx"],
                    }
                    cached[pid] = row
                    out_f.write(json.dumps(row) + "\n")
                    out_f.flush()
                    if (idx + 1) % 20 == 0:
                        print(f"  [{tag}] {idx+1}/{len(todo)} done", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            log_file.close()
            time.sleep(1.0)
    return cached


def run_smoke():
    photos = [p for p in json.loads((EVAL / "role_bench_features.json").read_text(encoding="utf8"))["photos"]
              if p["source_dataset"] != "user_upload"]
    p = next(x for x in photos if len(x["faces"]) >= 4)
    proc, log_file, load_s = tqo.start_server(
        MODELS_DIR / "Qwen3.5-2B-Q4_0.gguf",
        MODELS_DIR / "mmproj-F16.gguf",
        "exp_smoke",
    )
    try:
        with zipfile.ZipFile(BUILD / "WIDER_val.zip") as wider, zipfile.ZipFile(BUILD / "coco-val.zip") as coco:
            img = load_image(p, wider, coco)
            res = query_llama(img, p["faces"], use_grammar=True, text_first=False, outward_pad_small=False)
            print("SMOKE photo:", p["photo_id"], "faces:", len(p["faces"]))
            print("SMOKE content:", res["content"])
            print("SMOKE roles:", res["roles"], "missing:", res["missing"])
            print("SMOKE probs:", {k: round(v, 4) for k, v in res["probs"].items()})
            print("SMOKE both_lp_count:", res["both_lp_count"], "/", len(p["faces"]), "wall_ms:", round(res["wall_ms"], 1))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_file.close()


def asked_pid_set(dataset_test: bool, small23_secondlook: bool = False) -> tuple[list, set]:
    stem = "role_v2" if dataset_test else "role_bench"
    photos = [p for p in json.loads((EVAL / f"{stem}_features.json").read_text(encoding="utf8"))["photos"]
              if p["source_dataset"] != "user_upload"]
    if dataset_test:
        base_rows = ra.records("replay_v2_aux.jsonl")
    else:
        base_rows = sum((ra.records("replay_before_" + s + ".jsonl") for s in ("dev", "holdout", "aux")), [])
    base = {(r["photo_id"], r["face_idx"]): r for r in base_rows}
    pids = set()
    for p in photos:
        pid = p["photo_id"]
        fs = p["faces"]
        initial = [base[pid, f["idx"]] for f in fs]
        uncertain = [tqo.classify_face_gate(p, f, r) == "UNCERTAIN" for f, r in zip(fs, initial)]
        kept = [int(r["pred_primary"]) for r in initial]
        small = [0.028 <= f["rel_w"] < 0.095 for f in fs]
        scene = p["scene_person_count"]
        normal = (len(fs) >= 2 or p["has_no_fg"] or scene >= 2) and any(
            u and (not k or f["ai_saliency"] < 0.35) for u, k, f in zip(uncertain, kept, fs)
        )
        max_rel_w = max((f["rel_w"] for f in fs), default=0.0)
        extra = [
            (
                (scene >= 4 or sum(small) >= 2)
                or (small23_secondlook and scene in (2, 3) and max_rel_w >= 0.095 and f["rel_w"] <= max_rel_w * 0.72)
            )
            and s and k and not (normal and u)
            for f, s, k, u in zip(fs, small, kept, uncertain)
        ]
        if normal or any(extra):
            pids.add(pid)
    return photos, pids


def run_dev():
    photos, pids = asked_pid_set(False, small23_secondlook=False)
    _, pids_23 = asked_pid_set(False, small23_secondlook=True)
    all_pids = pids | pids_23

    # Baseline cached F16
    base_f16 = {r["photo_id"]: r for r in ra.records("vlm_bench/results_qwen35_2b_q40_f16mm_v1json_768.jsonl")}
    m_base, c_base, miss_base, w_base = eval_variant(False, base_f16, small23_secondlook=False)
    print(f"DEV BASELINE (cached F16): {m_base} calls={c_base} missing={miss_base} cached_ms={w_base:.0f}")

    # A: Grammar only (F16)
    r_gram = run_bench_pass("dev_f16_gram", photos, all_pids, "mmproj-F16.gguf", True, False, False)
    m_a, c_a, miss_a, w_a = eval_variant(False, r_gram, small23_secondlook=False)
    print(f"DEV EXP-A (F16 + grammar): {m_a} calls={c_a} missing={miss_a} wall_ms={w_a:.0f}")

    # D on EXP-A: + 2-3 person singleton secondLook
    m_d, c_d, miss_d, w_d = eval_variant(False, r_gram, small23_secondlook=True)
    print(f"DEV EXP-AD (+ 2-3 person small secondLook): {m_d} calls={c_d} missing={miss_d} wall_ms={w_d:.0f}")

    # B: Grammar + text_first (KV prefix ordering)
    r_tfirst = run_bench_pass("dev_f16_gram_tfirst", photos, pids, "mmproj-F16.gguf", True, True, False)
    m_b, c_b, miss_b, w_b = eval_variant(False, r_tfirst, small23_secondlook=False)
    print(f"DEV EXP-B (F16 + grammar + text_first): {m_b} calls={c_b} missing={miss_b} wall_ms={w_b:.0f}")

    # C: Grammar + outward padded small SoM boxes
    r_pad = run_bench_pass("dev_f16_gram_pad", photos, pids, "mmproj-F16.gguf", True, False, True)
    m_c, c_c, miss_c, w_c = eval_variant(False, r_pad, small23_secondlook=False)
    print(f"DEV EXP-C (F16 + grammar + outward_pad_small): {m_c} calls={c_c} missing={miss_c} wall_ms={w_c:.0f}")


def run_v2(use_text_first: bool, use_pad: bool, use_small23: bool):
    photos, pids = asked_pid_set(True, small23_secondlook=use_small23)
    base_f16 = {r["photo_id"]: r for r in ra.records("v2_qwen_f16.jsonl")}
    m_bf, c_bf, miss_bf, w_bf = eval_variant(True, base_f16, small23_secondlook=False)
    print(f"V2 BASELINE F16: {m_bf} calls={c_bf} missing={miss_bf} cached_ms={w_bf:.0f}")

    base_q8 = {r["photo_id"]: r for r in ra.records("v2_qwen_q8.jsonl")}
    m_bq, c_bq, miss_bq, w_bq = eval_variant(True, base_q8, small23_secondlook=False)
    print(f"V2 BASELINE Q8 : {m_bq} calls={c_bq} missing={miss_bq} cached_ms={w_bq:.0f}")

    r_f16 = run_bench_pass("v2_final_f16", photos, pids, "mmproj-F16.gguf", True, use_text_first, use_pad)
    m_af, c_af, miss_af, w_af = eval_variant(True, r_f16, small23_secondlook=use_small23)
    print(f"V2 FINAL F16   : {m_af} calls={c_af} missing={miss_af} wall_ms={w_af:.0f}")

    r_q8 = run_bench_pass("v2_final_q8", photos, pids, "mmproj-Q8_0.gguf", True, use_text_first, use_pad)
    m_aq, c_aq, miss_aq, w_aq = eval_variant(True, r_q8, small23_secondlook=use_small23)
    print(f"V2 FINAL Q8    : {m_aq} calls={c_aq} missing={miss_aq} wall_ms={w_aq:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "dev", "v2"])
    ap.add_argument("--text-first", action="store_true")
    ap.add_argument("--pad-small", action="store_true")
    ap.add_argument("--small23", action="store_true")
    args = ap.parse_args()
    if args.mode == "smoke":
        run_smoke()
    elif args.mode == "dev":
        run_dev()
    else:
        run_v2(args.text_first, args.pad_small, args.small23)
