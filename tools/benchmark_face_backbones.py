"""Export normalized embeddings for FaceBackboneReplay.java. Run from the repository root."""
import argparse
import io
import sys
import tarfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image


MODELS = {
    "glint": "glintr100_fp16.onnx",
    "ada": "adaface_ir_50.onnx",
    "edge": "edgeface_base.onnx",
    "lvt": "lvface_t_glint360k.onnx",
    "ada101": "adaface_ir_101.onnx",
    "ada101fp16": "adaface_ir_101_fp16.onnx",
    "lvs": "lvface_s_glint360k.onnx",
}


def cohorts(keys):
    people = defaultdict(list)
    for i, key in enumerate(keys):
        people[key.split("/")[-2]].append(i)
    for views in (8, 6):
        rng = random.Random(3992)
        ids = [i for v in people.values() if len(v) >= views and (views == 8 or len(v) < 8)
               for i in rng.sample(v, views)]
        yield views, ids


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def embed(model, name, images):
    if name.startswith("ada"):
        images = images[:, :, :, ::-1]
    images = (images.astype(np.float32) - 127.5) / 127.5
    images = np.concatenate((images, images[:, :, ::-1])).transpose(0, 3, 1, 2)
    key = model.get_inputs()[0].name
    batch = model.get_inputs()[0].shape[0]
    if isinstance(batch, int) and batch == 1:
        rows = np.concatenate([model.run(None, {key: np.ascontiguousarray(x[None])})[0] for x in images])
    else:
        rows = model.run(None, {key: np.ascontiguousarray(images)})[0]
    a, b = np.split(unit(rows), 2)
    vectors = unit(a + b)
    assert vectors.shape == (len(images) // 2, 512)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    return vectors


def export(name, model, images):
    assert images.dtype == np.uint8 and images.shape[1:] == (112, 112, 3)
    t0 = perf_counter()
    size = 1 if isinstance(model.get_inputs()[0].shape[0], int) else 8
    vectors = np.concatenate([embed(model, name, images[i:i+size]) for i in range(0, len(images), size)])
    print(name, len(vectors), "total seconds", round(perf_counter()-t0, 2), flush=True)
    return vectors.astype("<f4")


def audit_crops(keys, crops):
    """LFW centers the labeled subject. Test this choice separately from max confidence."""
    sys.path.insert(0, str(Path("build/eval").resolve()))
    from bench_face_detectors import ScrfdDetector
    from bench_lfw_identity import align_face
    ort.set_default_logger_severity(3)
    detector = ScrfdDetector("app/src/main/flagship_assets/face_detection_scrfd_10g.onnx", input_size=320)
    positions = {key: i for i, key in enumerate(keys)}
    changed = {}
    multi = 0
    with tarfile.open("build/eval/datasets/lfw.tgz", "r|gz") as archive:
        for member in archive:
            if member.name not in positions:
                continue
            i = positions.pop(member.name)
            image = Image.open(io.BytesIO(archive.extractfile(member).read())).convert("RGB")
            boxes, _, points = detector.detect(image, threshold=.30, content_size=320)
            if not boxes or not np.array_equal(np.asarray(align_face(image, points[0])), crops[i]):
                raise ValueError(f"Original crop did not reproduce at row {i}")
            if len(boxes) > 1:
                multi += 1
                centers = np.array([[(l+r)/2, (t+b)/2] for l, t, r, b in boxes])
                nearest = np.linalg.norm(centers - np.array(image.size)*.5, axis=1).argmin()
                if nearest:
                    changed[i] = np.asarray(align_face(image, points[nearest]))
    if positions:
        raise ValueError("LFW archive does not match crop cache")
    print("Multiple faces", multi, "changed", len(changed))
    return sorted(changed), np.stack([changed[i] for i in sorted(changed)])


def variants(name, model, crops, edits, probes, root):
    # Reuse unchanged embeddings from the ordinary replay.
    base = np.fromfile(root / (name + ".dat"), dtype="<f4").reshape(len(crops), 512)
    fixed = crops.copy()
    fixed[edits["indices"]] = edits["images"]
    base[edits["indices"]] = export(name, model, edits["images"])
    (root / "center").mkdir(exist_ok=True)
    base.tofile(root / "center" / (name + ".dat"))
    # One low-detail probe per person, kept in the same position in the scan.
    def soften(image):
        linear = Image.Resampling.BILINEAR
        return np.asarray(Image.fromarray(image).resize((20, 20), linear).resize((112, 112), linear))
    base[probes] = export(name, model, np.stack([soften(fixed[i]) for i in probes]))
    (root / "small").mkdir(exist_ok=True)
    base.tofile(root / "small" / (name + ".dat"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--cache", type=Path, default=Path("build/eval/cache/lfw_aligned_112.npz"))
    parser.add_argument("--out", type=Path, default=Path("build/backbones"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true", help="Time one face with its mirror per call")
    mode.add_argument("--variants", action="store_true", help="Audit subject selection and test low resolution")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.cache, allow_pickle=False) as data:
        sets = list(cohorts(data["keys"]))
        indices = [i for _, ids in sets for i in ids]
        keys = data["keys"][indices]
        crops = data["crops"][indices]
    print("Cohorts (views, people)", [(n, len(ids)//n) for n, ids in sets], flush=True)
    if args.variants:
        audit = args.out / "center.npz"
        if not audit.exists():
            changed, images = audit_crops(keys, crops)
            np.savez(audit, indices=changed, images=images)
        with np.load(audit, allow_pickle=False) as data:
            edits = dict(data)
        probes = [i for i in range(len(indices)) if i % 8 == 0 and i < 560 or i >= 560 and (i-560) % 6 == 0]
    for name in args.models:
        path = Path("build/eval/models") / MODELS[name]
        print(name, path.stat().st_size, sha256(path.read_bytes()).hexdigest(), flush=True)
        model = session(path)
        if args.timing:
            samples = []
            for frame in crops[:35]:
                start = perf_counter()
                embed(model, name, frame[None])
                samples.append(1000 * (perf_counter()-start))
            print(name, "median/p90 ms", np.percentile(samples[5:], [50, 90]).round(2), flush=True)
        elif args.variants:
            variants(name, model, crops, edits, probes, args.out)
        else:
            export(name, model, crops).tofile(args.out / (name + ".dat"))
        del model


if __name__ == "__main__":
    main()
