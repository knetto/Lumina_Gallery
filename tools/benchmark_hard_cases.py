"""Generate hard-case face & real Oxford cat benchmarks for Java replay."""
import argparse
import io
import random
import tarfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance, ImageFilter

from benchmark_face_backbones import MODELS, cohorts, embed, session


CAT_BREEDS = [
    "Abyssinian",
    "Bengal",
    "Birman",
    "Bombay",
    "British_Shorthair",
    "Egyptian_Mau",
    "Maine_Coon",
    "Persian",
    "Ragdoll",
    "Russian_Blue",
    "Siamese",
    "Sphynx",
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PATCH_WEIGHT = 0.08


def degrade_face(img_arr: np.ndarray, regime: int, seed: int) -> np.ndarray:
    img = Image.fromarray(img_arr)
    rng = np.random.default_rng(seed)
    r = regime % 5
    if r == 0:
        # Dark sunglasses band across eyes
        out = img_arr.copy()
        out[36:56, 18:94] = (out[36:56, 18:94].astype(np.float32) * 0.08 + 8).astype(np.uint8)
        return out
    if r == 1:
        # Low-light underexposure + mild sensor noise
        arr = (img_arr.astype(np.float32) / 255.0) ** 2.4 * 175.0
        noise = rng.normal(0.0, 5.0, size=arr.shape)
        return np.clip(arr + noise, 0, 255).astype(np.uint8)
    if r == 2:
        # Motion/defocus blur + JPEG recompression
        blurred = img.filter(ImageFilter.GaussianBlur(radius=2.0))
        buf = io.BytesIO()
        blurred.save(buf, format="JPEG", quality=25)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))
    if r == 3:
        # Harsh flash overexposure
        bright = ImageEnhance.Brightness(img).enhance(1.65)
        return np.asarray(bright)
    # 20-degree head tilt with border color replication via edge pad/crop
    w, h = img.size
    arr = np.pad(img_arr, ((16, 16), (16, 16), (0, 0)), mode="edge")
    rot = Image.fromarray(arr).rotate(20.0, resample=Image.Resampling.BILINEAR)
    rw, rh = rot.size
    left = (rw - w) // 2
    top = (rh - h) // 2
    return np.asarray(rot.crop((left, top, left + w, top + h)))


def build_hard_faces(cache_path: Path, out_root: Path):
    hard_dir = out_root / "hard"
    hard_dir.mkdir(parents=True, exist_ok=True)
    expected_bytes = (70 * 8 + 83 * 6) * 512 * 4
    glint_out = hard_dir / "glint.dat"
    ada_out = hard_dir / "ada101fp16.dat"
    if glint_out.exists() and ada_out.exists() and glint_out.stat().st_size == expected_bytes and ada_out.stat().st_size == expected_bytes:
        print("Reusing existing build/backbones/hard/{glint,ada101fp16}.dat")
        return

    with np.load(cache_path, allow_pickle=False) as data:
        sets = list(cohorts(data["keys"]))
        indices = [i for _, ids in sets for i in ids]
        crops = data["crops"][indices].copy()
    with np.load(out_root / "center.npz", allow_pickle=False) as cdata:
        crops[cdata["indices"]] = cdata["images"]

    degraded_indices = []
    degraded_images = []
    start = 0
    for cohort_idx, (views, ids) in enumerate(sets):
        people = len(ids) // views
        for p in range(people):
            base = start + p * views
            for v in (0, 1):
                idx = base + v
                degraded_indices.append(idx)
                degraded_images.append(degrade_face(crops[idx], regime=(p * 2 + v + cohort_idx), seed=1000 + idx))
        start += len(ids)
    degraded_batch = np.stack(degraded_images)
    print(f"Embedding {len(degraded_batch)} degraded views for 153 people...", flush=True)

    for name in ("glint", "ada101fp16"):
        center_vec = np.fromfile(out_root / "center" / f"{name}.dat", dtype="<f4").reshape(len(crops), 512).copy()
        model = session(Path("build/eval/models") / MODELS[name])
        t0 = perf_counter()
        vecs = np.concatenate([embed(model, name, degraded_batch[i:i + 8]) for i in range(0, len(degraded_batch), 8)])
        center_vec[degraded_indices] = vecs.astype("<f4")
        center_vec.tofile(hard_dir / f"{name}.dat")
        print(f"Saved {hard_dir / (name + '.dat')} in {perf_counter() - t0:.2f}s", flush=True)


def unit1(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(n, 1e-8)).astype(np.float32)


def zero_center_norm(v: np.ndarray) -> np.ndarray:
    return unit1(v - float(v.mean()))


def letterbox_square(img: Image.Image, size: int = 224) -> Image.Image:
    w, h = img.size
    scale = min(size / w, size / h)
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))
    resized = img.resize((dw, dh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (124, 116, 104))
    canvas.paste(resized, ((size - dw) // 2, (size - dh) // 2))
    return canvas


def dino_embed_batch(sess: ort.InferenceSession, in_name: str, images: list[Image.Image]) -> np.ndarray:
    out_vecs = []
    for img in images:
        sq = letterbox_square(img, 224)
        arr = (np.asarray(sq, dtype=np.float32) / 255.0 - MEAN) / STD
        flip = arr[:, ::-1, :]
        pair = np.stack([arr, flip], axis=0).transpose(0, 3, 1, 2).astype(np.float32)
        toks = sess.run(None, {in_name: pair})[0]  # (2, T, 384)
        views = []
        for vi in range(2):
            cls_n = zero_center_norm(toks[vi, 0])
            patch_start = toks.shape[1] - 256
            patches = toks[vi, patch_start:]
            p_mean = zero_center_norm(patches.mean(axis=0))
            views.append(unit1(cls_n * (1.0 - PATCH_WEIGHT) + p_mean * PATCH_WEIGHT))
        out_vecs.append(unit1(views[0] + views[1]))
    return np.stack(out_vecs)


def make_pet_views(img: Image.Image, bndbox: tuple[int, int, int, int], seed: int) -> tuple[list[Image.Image], list[Image.Image]]:
    w, h = img.size
    xmin, ymin, xmax, ymax = bndbox
    bw = max(16, xmax - xmin)
    bh = max(16, ymax - ymin)
    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0

    # View 0: original whole + tight XML head crop
    head0 = img.crop((xmin, ymin, xmax, ymax))
    # View 1: looser/offset framing + warm sunlight cast
    pad_w, pad_h = int(bw * 1.4), int(bh * 1.4)
    bx1 = max(0, int(cx - pad_w))
    by1 = max(0, int(cy - pad_h * 0.7))
    bx2 = min(w, int(cx + pad_w))
    by2 = min(h, int(cy + pad_h * 1.6))
    body1 = img.crop((bx1, by1, bx2, by2)) if bx2 > bx1 + 20 and by2 > by1 + 20 else img
    arr1 = np.asarray(body1, dtype=np.float32) * np.array([1.08, 1.0, 0.88], dtype=np.float32)
    body1 = Image.fromarray(np.clip(arr1, 0, 255).astype(np.uint8))
    h1 = Image.fromarray(np.clip(np.asarray(head0, dtype=np.float32) * np.array([1.08, 1.0, 0.88], dtype=np.float32), 0, 255).astype(np.uint8))
    # View 2: cool shadow + mild Gaussian blur
    body2 = Image.fromarray(np.clip(np.asarray(img, dtype=np.float32) * np.array([0.86, 0.94, 1.12], dtype=np.float32), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    h2 = Image.fromarray(np.clip(np.asarray(head0, dtype=np.float32) * np.array([0.86, 0.94, 1.12], dtype=np.float32), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    # View 3: slight tilt + tighter central crop
    tilt_deg = 10.0 if (seed % 2 == 0) else -10.0
    body3 = img.crop((max(0, int(w * 0.08)), max(0, int(h * 0.08)), min(w, int(w * 0.92)), min(h, int(h * 0.92)))).rotate(tilt_deg, resample=Image.Resampling.BILINEAR)
    h3 = img.crop((max(0, xmin - int(bw * 0.15)), max(0, ymin - int(bh * 0.15)), min(w, xmax + int(bw * 0.15)), min(h, ymax + int(bh * 0.15)))).rotate(tilt_deg, resample=Image.Resampling.BILINEAR)
    return [img, body1, body2, body3], [head0, h1, h2, h3]


def build_oxford_cats(cats_per_breed: int = 12) -> Path:
    out_path = Path("build/eval/cache/oxford_cats_trackc.f32")
    expected = len(CAT_BREEDS) * cats_per_breed * 4 * 2 * 384 * 4
    if out_path.exists() and out_path.stat().st_size == expected:
        print(f"Reusing existing {out_path}")
        return out_path

    ann_by_stem = {}
    with tarfile.open("build/eval/datasets/oxford_annotations.tar.gz", "r:gz") as atar:
        for m in atar:
            if not m.name.endswith(".xml"):
                continue
            stem = Path(m.name).stem
            breed = "_".join(stem.split("_")[:-1])
            if breed not in CAT_BREEDS:
                continue
            root = ET.fromstring(atar.extractfile(m).read())
            obj = root.find("object")
            if obj is None:
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            box = tuple(int(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            ann_by_stem[stem] = (breed, box)

    by_breed = defaultdict(list)
    for stem, (breed, box) in sorted(ann_by_stem.items()):
        by_breed[breed].append((stem, box))

    selected = {}
    for breed in CAT_BREEDS:
        rng = random.Random(2026)
        chosen = rng.sample(by_breed[breed], cats_per_breed)
        for stem, box in chosen:
            selected[stem] = (breed, box)

    img_bytes = {}
    with tarfile.open("build/eval/datasets/oxford_images.tar.gz", "r:gz") as itar:
        for m in itar:
            if not m.name.endswith(".jpg"):
                continue
            stem = Path(m.name).stem
            if stem in selected:
                img_bytes[stem] = itar.extractfile(m).read()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    sess = ort.InferenceSession("build/eval/models/dinov2_small_int8.onnx", opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    rows = []
    ordered_stems = [stem for breed in CAT_BREEDS for stem, _ in sorted(k for k in by_breed[breed] if k[0] in selected)]
    t0 = perf_counter()
    for idx, stem in enumerate(ordered_stems):
        breed, box = selected[stem]
        img = Image.open(io.BytesIO(img_bytes[stem])).convert("RGB")
        bodies, heads = make_pet_views(img, box, idx)
        b_vecs = dino_embed_batch(sess, in_name, bodies)
        h_vecs = dino_embed_batch(sess, in_name, heads)
        for v in range(4):
            rows.append(np.concatenate([b_vecs[v], h_vecs[v]]).astype("<f4"))
    mat = np.stack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mat.tofile(out_path)
    print(f"Embedded {len(ordered_stems)} real Oxford cats ({len(mat)} views) in {perf_counter() - t0:.2f}s -> {out_path}", flush=True)

    # Print clean real same-breed impostor vs self-view statistics on original photos
    orig_body = mat[0::4, :384]
    orig_head = mat[0::4, 384:]
    same_breed_b = []
    same_breed_h = []
    for b_idx in range(len(CAT_BREEDS)):
        sl = slice(b_idx * cats_per_breed, (b_idx + 1) * cats_per_breed)
        sb = orig_body[sl] @ orig_body[sl].T
        sh = orig_head[sl] @ orig_head[sl].T
        iu = np.triu_indices(cats_per_breed, 1)
        same_breed_b.extend(sb[iu].tolist())
        same_breed_h.extend(sh[iu].tolist())
    pos_b = [float(mat[i * 4, :384] @ mat[i * 4 + v, :384]) for i in range(len(ordered_stems)) for v in range(1, 4)]
    pos_h = [float(mat[i * 4, 384:] @ mat[i * 4 + v, 384:]) for i in range(len(ordered_stems)) for v in range(1, 4)]
    print(
        f"Oxford-IIIT 12-breed stats ({len(same_breed_b)} distinct same-breed cat pairs): "
        f"impostor_body mean={np.mean(same_breed_b):.3f} p99={np.percentile(same_breed_b, 99):.3f} max={np.max(same_breed_b):.3f} | "
        f"impostor_head mean={np.mean(same_breed_h):.3f} p99={np.percentile(same_breed_h, 99):.3f} max={np.max(same_breed_h):.3f} | "
        f"self_body mean={np.mean(pos_b):.3f} min={np.min(pos_b):.3f} | self_head mean={np.mean(pos_h):.3f} min={np.min(pos_h):.3f}"
    )
    return out_path


def build_diverse_disguise_faces(cache_path: Path, out_root: Path):
    div_dir = out_root / "diverse"
    div_dir.mkdir(parents=True, exist_ok=True)
    expected_bytes = (70 * 8 + 83 * 6) * 512 * 4
    ada_out = div_dir / "ada101fp16.dat"
    if ada_out.exists() and ada_out.stat().st_size == expected_bytes:
        print("Reusing existing build/backbones/diverse/ada101fp16.dat")
        return

    with np.load(cache_path, allow_pickle=False) as data:
        sets = list(cohorts(data["keys"]))
        indices = [i for _, ids in sets for i in ids]
        crops = data["crops"][indices].copy()
    with np.load(out_root / "center.npz", allow_pickle=False) as cdata:
        crops[cdata["indices"]] = cdata["images"]

    disguise_indices = []
    disguise_images = []
    start = 0
    for views, ids in sets:
        people = len(ids) // views
        for p in range(people):
            base = start + p * views
            for v in (0, 1):
                idx = base + v
                arr = crops[idx].copy()
                # Heavy sunglasses + lower-face neck warmer/mask disguise
                arr[34:56, 16:96] = (arr[34:56, 16:96].astype(np.float32) * 0.06 + 6).astype(np.uint8)
                arr[72:108, 22:90] = np.array([28, 32, 42], dtype=np.uint8)
                if v == 1:
                    arr = np.clip((arr.astype(np.float32) / 255.0) ** 1.65 * 220.0, 0, 255).astype(np.uint8)
                disguise_indices.append(idx)
                disguise_images.append(arr)
        start += len(ids)
    batch = np.stack(disguise_images)
    center_vec = np.fromfile(out_root / "center" / "ada101fp16.dat", dtype="<f4").reshape(len(crops), 512).copy()
    model = session(Path("build/eval/models") / MODELS["ada101fp16"])
    t0 = perf_counter()
    vecs = np.concatenate([embed(model, "ada101fp16", batch[i:i + 8]) for i in range(0, len(batch), 8)])
    center_vec[disguise_indices] = vecs.astype("<f4")
    center_vec.tofile(ada_out)
    print(f"Saved {ada_out} in {perf_counter() - t0:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces-only", action="store_true")
    parser.add_argument("--cats-only", action="store_true")
    parser.add_argument("--diverse", action="store_true")
    args = parser.parse_args()
    if args.diverse:
        build_diverse_disguise_faces(Path("build/eval/cache/lfw_aligned_112.npz"), Path("build/backbones"))
        return
    if not args.cats_only:
        build_hard_faces(Path("build/eval/cache/lfw_aligned_112.npz"), Path("build/backbones"))
    if not args.faces_only:
        build_oxford_cats(12)


if __name__ == "__main__":
    main()
