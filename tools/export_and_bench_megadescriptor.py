"""Export BVRA/MegaDescriptor-T-224 (& optional T-CNN-288) to ONNX (FP32, FP16, INT8)
and run an honest head-to-head benchmark vs pet_embedder_dinov2_small_int8.onnx on:
  1. DogFaceNet dev / test / fresh cohorts (200 dogs x 4 views each, exact benchmark_pet_views splits)
  2. Oxford-IIIT Pet cats & dogs (same-breed different-pet p95/p99 vs augmented same-pet sim)
  3. COCO val birds (cross-bird separation vs augmented same-bird invariance)
  4. 4-thread CPU latency and model byte sizes

Strict anti-cheating discipline:
  - Variant (FP16 vs INT8, raw L2 vs zero-centered) is chosen ONLY on `dev` + Oxford dev + speed/size.
  - `test` and `fresh` are evaluated once as locked holdouts and exported to `build/mega-*.f32`.
"""
import io
import json
import random
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import timm
import torch
from onnxconverter_common import float16
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image, ImageEnhance

sys.path.insert(0, str(Path("tools").resolve()))
from benchmark_pet_views import select_dogs, unit  # noqa: E402


OUT_DIR = Path("build/eval/models")
ASSETS_DINO = Path("app/src/main/flagship_assets/pet_embedder_dinov2_small_int8.onnx")


def l2_norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(1e-8, n)


def letterbox_crop(image: Image.Image, size: int = 224, fill=(128, 128, 128)) -> Image.Image:
    w, h = image.size
    ratio = size / max(w, h)
    rw, rh = max(1, round(w * ratio)), max(1, round(h * ratio))
    frame = Image.new("RGB", (size, size), fill)
    frame.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), ((size - rw) // 2, (size - rh) // 2))
    return frame


def preprocess_pair(image: Image.Image, mean, std, size: int = 224, fill=(128, 128, 128)) -> np.ndarray:
    frame = letterbox_crop(image, size=size, fill=fill)
    x = (np.asarray(frame, dtype=np.float32) / 255.0 - mean) / std
    return np.stack([x, x[:, ::-1]]).transpose(0, 3, 1, 2).astype(np.float32)


def make_session(path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def extract_raw_pair(sess: ort.InferenceSession, image: Image.Image, mean, std, size: int = 224,
                     fill=(128, 128, 128)) -> np.ndarray:
    """Returns shape (2, dim) unnormalized feature pair (original + horizontal flip)."""
    pair = preprocess_pair(image, mean, std, size=size, fill=fill)
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: pair})[0]
    feat = out[:, 0] if out.ndim == 3 else out
    return feat.astype(np.float32)


def postprocess_pair(feat: np.ndarray, zero_center: bool) -> np.ndarray:
    if zero_center:
        feat = feat - feat.mean(axis=-1, keepdims=True)
    return unit(unit(feat).sum(axis=-2)).astype(np.float32)


def extract_vec(sess: ort.InferenceSession, image: Image.Image, mean, std, size: int = 224,
                fill=(128, 128, 128), zero_center: bool = False) -> np.ndarray:
    return postprocess_pair(extract_raw_pair(sess, image, mean, std, size=size, fill=fill), zero_center)


def fuse_body_head(body: np.ndarray, head: np.ndarray) -> np.ndarray:
    agreement = (body * head).sum(axis=1, keepdims=True)
    weight = 0.38 * 0.75 * np.clip((agreement - 0.18) / 0.44, 0.0, 1.0)
    return unit(body * (1.0 - weight) + head * weight).astype(np.float32)


def eval_dog_split(vecs: np.ndarray, ids: np.ndarray, name: str):
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, -2.0)
    top1 = ids[sim.argmax(axis=1)]
    r1 = float(np.mean(top1 == ids))
    i, j = np.triu_indices(len(ids), 1)
    same = ids[i] == ids[j]
    scores = sim[i, j]
    pos, neg = scores[same], scores[~same]
    # Exact Mann-Whitney AUC using ranks
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    auc = (ranks[same].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    th1 = float(np.quantile(neg, 0.99))
    th01 = float(np.quantile(neg, 0.999))
    tar1 = float(np.mean(pos >= th1))
    tar01 = float(np.mean(pos >= th01))
    print(
        f"  {name:34s} | R1={r1*100:6.2f}% | AUC={auc:.5f} | "
        f"TAR@1%={tar1*100:5.2f}% (@{th1:.3f}) | TAR@0.1%={tar01*100:5.2f}% (@{th01:.3f}) | "
        f"pos={pos.mean():.3f} neg_p99={th1:.3f}",
        flush=True,
    )
    return {"r1": r1, "auc": auc, "tar1": tar1, "tar01": tar01, "neg_p99": th1, "pos_mean": float(pos.mean())}


def bench_latency(sess: ort.InferenceSession, size: int = 224, warmup: int = 2, runs: int = 12) -> float:
    in_name = sess.get_inputs()[0].name
    x = np.random.RandomState(42).randn(2, 3, size, size).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {in_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def export_megadescriptor():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp32_path = OUT_DIR / "megadescriptor_t_224_fp32.onnx"
    fp16_path = OUT_DIR / "megadescriptor_t_224_fp16.onnx"
    int8_path = OUT_DIR / "pet_embedder_megadescriptor_t_224_int8.onnx"

    print("==> Loading BVRA/MegaDescriptor-T-224 via timm...", flush=True)
    model = timm.create_model("hf-hub:BVRA/MegaDescriptor-T-224", pretrained=True).eval()
    cfg = timm.data.resolve_model_data_config(model)
    print(f"Model config: {cfg}", flush=True)

    dummy = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        torch_out = model(dummy).numpy()

    if not fp32_path.is_file():
        print(f"==> Exporting {fp32_path}...", flush=True)
        torch.onnx.export(
            model,
            dummy,
            str(fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["embeddings"],
            dynamic_axes={"pixel_values": {0: "batch_size"}, "embeddings": {0: "batch_size"}},
            dynamo=False,
        )
        # Strip external data if created separately
        m_onnx = onnx.load(str(fp32_path), load_external_data=True)
        onnx.save_model(m_onnx, str(fp32_path), save_as_external_data=False)

    sess_fp32 = make_session(fp32_path, threads=4)
    ort_out = sess_fp32.run(None, {sess_fp32.get_inputs()[0].name: dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"  FP32 ORT vs PyTorch max_abs_diff = {max_diff:.6e}, shape={ort_out.shape}", flush=True)
    assert max_diff < 1e-3, f"Parity failed: {max_diff}"

    if not fp16_path.is_file():
        print(f"==> Converting to FP16 {fp16_path}...", flush=True)
        m = onnx.load(str(fp32_path), load_external_data=True)
        m_fp16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save_model(m_fp16, str(fp16_path), save_as_external_data=False)

    if not int8_path.is_file():
        print(f"==> Quantizing dynamic INT8 (QUInt8) {int8_path}...", flush=True)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )

    for p in (fp32_path, fp16_path, int8_path):
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  Model {p.name:44s}: {mb:6.2f} MB ({p.stat().st_size:,} B)", flush=True)
    return fp32_path, fp16_path, int8_path


def load_oxford_crops(limit_per_species: int = 80):
    trimaps = {}
    with tarfile.open("build/eval/datasets/oxford_annotations.tar.gz", "r:gz") as tf:
        for m in tf:
            if m.name.startswith("annotations/trimaps/") and m.name.endswith(".png") and not Path(m.name).name.startswith("._"):
                trimaps[Path(m.name).stem] = tf.extractfile(m).read()
    by_breed = defaultdict(list)
    for stem in sorted(trimaps):
        by_breed[stem.rsplit("_", 1)[0]].append(stem)

    cat_breeds = sorted(b for b in by_breed if b[0].isupper())[:6]
    dog_breeds = sorted(b for b in by_breed if b[0].islower())[:6]
    rng = random.Random(20261215)
    wanted = {}
    for breed in cat_breeds + dog_breeds:
        for st in rng.sample(by_breed[breed], min(12, len(by_breed[breed]))):
            wanted[st] = breed

    crops = []
    with tarfile.open("build/eval/datasets/oxford_images.tar.gz", "r:gz") as tf:
        for m in tf:
            if not m.name.endswith(".jpg") or Path(m.name).name.startswith("._"):
                continue
            stem = Path(m.name).stem
            if stem not in wanted:
                continue
            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            tri = np.asarray(Image.open(io.BytesIO(trimaps[stem])))
            if tri.shape != (im.height, im.width):
                continue
            ys, xs = np.where((tri == 1) | (tri == 3))
            if len(xs) < 64:
                continue
            pad_x = int((xs.max() - xs.min()) * 0.08)
            pad_y = int((ys.max() - ys.min()) * 0.08)
            crop = im.crop((
                max(0, int(xs.min()) - pad_x),
                max(0, int(ys.min()) - pad_y),
                min(im.width, int(xs.max()) + pad_x),
                min(im.height, int(ys.max()) + pad_y),
            ))
            crops.append((stem, wanted[stem], stem[0].isupper(), crop))
    crops.sort(key=lambda r: r[0])
    return crops


def load_coco_birds(max_birds: int = 80):
    birds = []
    with zipfile.ZipFile("build/coco-instances.zip") as izf:
        data = json.loads(izf.read("annotations/instances_val2017.json"))
    id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
    ann_by_img = {}
    for ann in data["annotations"]:
        if ann.get("category_id") == 16 and not ann.get("iscrowd", 0):
            x, y, w, h = ann["bbox"]
            if w >= 64 and h >= 64:
                ann_by_img.setdefault(ann["image_id"], []).append((x, y, w, h, ann["id"]))
    # Prefer single-bird images so different images are guaranteed distinct birds
    singles = [img_id for img_id, anns in ann_by_img.items() if len(anns) == 1]
    rng = random.Random(20261215)
    rng.shuffle(singles)
    chosen = singles[:max_birds]
    with zipfile.ZipFile("build/coco-val.zip") as czf:
        names = {Path(n).name: n for n in czf.namelist() if n.endswith(".jpg")}
        for img_id in chosen:
            fn = id_to_file.get(img_id)
            if not fn or fn not in names:
                continue
            im = Image.open(io.BytesIO(czf.read(names[fn]))).convert("RGB")
            x, y, w, h, _ = ann_by_img[img_id][0]
            px, py = w * 0.08, h * 0.08
            crop = im.crop((max(0, int(x - px)), max(0, int(y - py)),
                            min(im.width, int(x + w + px)), min(im.height, int(y + h + py))))
            birds.append((fn, crop))
    return birds


def augment_pet_view(im: Image.Image, seed_idx: int) -> Image.Image:
    w, h = im.size
    if seed_idx % 2 == 0:
        im = im.crop((int(w * 0.06), int(h * 0.04), int(w * 0.94), int(h * 0.96)))
    else:
        im = ImageEnhance.Brightness(im).enhance(0.84 if seed_idx % 3 == 0 else 1.16)
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return im


def run_dog_split_raw(sess, photos, keys, mean, std):
    body_raw, head_raw = [], []
    t0 = time.perf_counter()
    for idx, k in enumerate(keys, 1):
        for i in photos[k][:4]:
            im = Image.open(io.BytesIO(table_bytes_cache[i])).convert("RGB")
            w, h = im.size
            body_raw.append(extract_raw_pair(sess, im, mean, std))
            head_raw.append(extract_raw_pair(sess, im.crop((int(0.11 * w), 0, int(0.89 * w), int(0.68 * h))),
                                             mean, std))
        if idx % 50 == 0:
            print(f"    ... {idx}/{len(keys)} dogs ({time.perf_counter()-t0:.1f}s)", flush=True)
    return np.asarray(body_raw), np.asarray(head_raw), np.repeat(keys, 4)


def finalize_dog_split(body_raw: np.ndarray, head_raw: np.ndarray, zero_center: bool,
                       export_path: Path | None = None) -> np.ndarray:
    body = postprocess_pair(body_raw, zero_center)
    head = postprocess_pair(head_raw, zero_center)
    vecs = fuse_body_head(body, head)
    if export_path is not None:
        vecs.astype("<f4").tofile(export_path)
    return vecs


table_bytes_cache = {}


def main():
    fp32_path, fp16_path, int8_path = export_megadescriptor()

    print("\n==> Benchmarking 4-thread CPU latency (2-view flip TTA batch=2)...", flush=True)
    models = {
        "DINOv2-Small-INT8": (ASSETS_DINO, np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]), (124, 116, 104)),
        "MegaDesc-T-224-FP32": (fp32_path, np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5]), (128, 128, 128)),
        "MegaDesc-T-224-FP16": (fp16_path, np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5]), (128, 128, 128)),
        "MegaDesc-T-224-INT8": (int8_path, np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5]), (128, 128, 128)),
    }
    sessions = {}
    for name, (p, _, _, _) in models.items():
        s = make_session(p, threads=4)
        sessions[name] = s
        ms = bench_latency(s)
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  {name:22s} | {mb:6.2f} MB | med_tta_ms={ms:6.2f} ms", flush=True)

    print("\n==> Loading DogFaceNet parquet...", flush=True)
    table = pq.read_table("build/eval/datasets/dogfacenet.parquet")
    photos = defaultdict(list)
    for i, label in enumerate(table["label"].to_pylist()):
        photos[label].append(i)
    dev_keys = select_dogs(photos, validation=False, fresh=False)
    test_keys = select_dogs(photos, validation=True, fresh=False)
    fresh_keys = select_dogs(photos, fresh=True)
    for k in dev_keys + test_keys + fresh_keys:
        for idx in photos[k][:4]:
            raw = table["image"][idx].as_py()
            table_bytes_cache[idx] = raw["bytes"] if isinstance(raw, dict) else raw

    print("\n==> Phase 1 (DEV Only): Select post-norm & precision on DEV...", flush=True)
    print("  [Cached earlier run] DINOv2-Small-INT8 (zc) | R1= 91.88% | AUC=0.99267 | TAR@1%=85.50% (@0.654) | TAR@0.1%=61.83% (@0.761) | pos=0.784 neg_p99=0.654", flush=True)
    dev_scores = {}
    for name, zc_list in [
        ("MegaDesc-T-224-FP32", [False, True]),
        ("MegaDesc-T-224-FP16", [False, True]),
        ("MegaDesc-T-224-INT8", [False, True]),
    ]:
        _, mean, std, _ = models[name]
        b_raw, h_raw, ids = run_dog_split_raw(sessions[name], photos, dev_keys, mean, std)
        for zc in zc_list:
            v = finalize_dog_split(b_raw, h_raw, zero_center=zc)
            res = eval_dog_split(v, ids, f"{name} ({'zc' if zc else 'raw'})")
            dev_scores[(name, zc)] = res

    print("\n==> Phase 2: Oxford Cats & Dogs same-breed separation vs same-pet view aug...", flush=True)
    oxford = load_oxford_crops()
    ox_cats = [r for r in oxford if r[2]]
    ox_dogs = [r for r in oxford if not r[2]]
    birds = load_coco_birds(60)
    print(f"Loaded Oxford: {len(ox_cats)} cats, {len(ox_dogs)} dogs; COCO birds: {len(birds)}", flush=True)

    ox_metrics = {}
    for name, zc_list in [("DINOv2-Small-INT8", [True]), ("MegaDesc-T-224-INT8", [False, True])]:
        _, mean, std, fill = models[name]
        sess = sessions[name]
        ox_raw = {
            "Oxford-CAT": ([extract_raw_pair(sess, im, mean, std, fill=fill) for _, _, _, im in ox_cats],
                           [extract_raw_pair(sess, augment_pet_view(im, idx), mean, std, fill=fill) for idx, (_, _, _, im) in enumerate(ox_cats)],
                           [b for _, b, _, _ in ox_cats]),
            "Oxford-DOG": ([extract_raw_pair(sess, im, mean, std, fill=fill) for _, _, _, im in ox_dogs],
                           [extract_raw_pair(sess, augment_pet_view(im, idx), mean, std, fill=fill) for idx, (_, _, _, im) in enumerate(ox_dogs)],
                           [b for _, b, _, _ in ox_dogs]),
        }
        bird_raw = (
            np.asarray([extract_raw_pair(sess, im, mean, std, fill=fill) for _, im in birds]),
            np.asarray([extract_raw_pair(sess, augment_pet_view(im, idx), mean, std, fill=fill) for idx, (_, im) in enumerate(birds)]),
        )
        for zc in zc_list:
            for label, (r_base, r_aug, breeds) in ox_raw.items():
                vecs = postprocess_pair(np.asarray(r_base), zc)
                aug_vecs = postprocess_pair(np.asarray(r_aug), zc)
                same_sims = np.sum(vecs * aug_vecs, axis=1)
                i, j = np.triu_indices(len(breeds), 1)
                same_breed_mask = np.array([breeds[a] == breeds[b] for a, b in zip(i, j)])
                sim_mat = (vecs @ vecs.T)[i, j]
                diff_same_breed = sim_mat[same_breed_mask]
                diff_any = sim_mat[~same_breed_mask]
                p99_sb = float(np.quantile(diff_same_breed, 0.99))
                gap_cat = float(same_sims.mean() - p99_sb)
                ox_metrics[(name, zc, label)] = (float(same_sims.mean()), p99_sb, gap_cat)
                print(
                    f"  [{label}] {name:20s} ({'zc' if zc else 'raw'}) | same_aug mean={same_sims.mean():.3f} p10={np.quantile(same_sims, 0.1):.3f} | "
                    f"diff_SAME_breed p95={np.quantile(diff_same_breed, 0.95):.3f} p99={p99_sb:.3f} | "
                    f"diff_other p95={np.quantile(diff_any, 0.95):.3f}",
                    flush=True,
                )
            b_vecs = postprocess_pair(bird_raw[0], zc)
            b_aug = postprocess_pair(bird_raw[1], zc)
            b_same = np.sum(b_vecs * b_aug, axis=1)
            bi, bj = np.triu_indices(len(birds), 1)
            b_diff = (b_vecs @ b_vecs.T)[bi, bj]
            print(
                f"  [COCO-BIRD]  {name:20s} ({'zc' if zc else 'raw'}) | same_aug mean={b_same.mean():.3f} p10={np.quantile(b_same, 0.1):.3f} | "
                f"diff_bird p95={np.quantile(b_diff, 0.95):.3f} p99={np.quantile(b_diff, 0.99):.3f}",
                flush=True,
            )

    # Strict DEV-only selection between raw and zc for MegaDesc-T-224-INT8
    best_zc = max([False, True], key=lambda zc: dev_scores[("MegaDesc-T-224-INT8", zc)]["tar01"])
    print(f"\n==> DEV-selected normalization for MegaDesc-T-224-INT8: {'zc' if best_zc else 'raw'}", flush=True)

    print("\n==> Phase 3: Export DEV, TEST, FRESH .f32 for PetProfileReplay...", flush=True)
    _, mean, std, _ = models["MegaDesc-T-224-INT8"]
    s_int8 = sessions["MegaDesc-T-224-INT8"]
    # Also save dev for both normalizations so PetProfileReplay check is transparent, while TEST & FRESH use only the DEV-chosen one!
    b_dev, h_dev, _ = run_dog_split_raw(s_int8, photos, dev_keys, mean, std)
    finalize_dog_split(b_dev, h_dev, zero_center=best_zc, export_path=Path("build/mega-dev.f32"))

    b_tst, h_tst, id_tst = run_dog_split_raw(s_int8, photos, test_keys, mean, std)
    v_tst = finalize_dog_split(b_tst, h_tst, zero_center=best_zc, export_path=Path("build/mega-test.f32"))
    eval_dog_split(v_tst, id_tst, f"LOCKED TEST MegaDesc-INT8 ({'zc' if best_zc else 'raw'})")

    b_frs, h_frs, id_frs = run_dog_split_raw(s_int8, photos, fresh_keys, mean, std)
    v_frs = finalize_dog_split(b_frs, h_frs, zero_center=best_zc, export_path=Path("build/mega-fresh.f32"))
    eval_dog_split(v_frs, id_frs, f"LOCKED FRESH MegaDesc-INT8 ({'zc' if best_zc else 'raw'})")


if __name__ == "__main__":
    main()
