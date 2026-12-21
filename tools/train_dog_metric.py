"""Fit the dog visual metric (Rank-128 mean-centered regularized within-dog scatter)
from all DogFaceNet dogs strictly disjoint from test, fresh, unseen, holdout, and
the Android fixture exclusions. Reproduces app/src/main/resources/lumina/dog_metric_v1.bin."""
import io
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image

from benchmark_pet_views import extract, unit

RANK = 128
MAX_VIEWS_PER_DOG = 8


def disjoint_training_dogs(photos):
    eligible = sorted(k for k in photos if len(photos[k]) >= 4)
    excluded = set(random.Random(614037).sample(eligible, 6))
    dev = set(random.Random(801604).sample([k for k in eligible if k not in excluded], 200))
    excluded.update(dev)
    excluded.update(random.Random(614039).sample(eligible, 6))
    forbidden = set(random.Random(614037).sample(eligible, 6)) | set(random.Random(614039).sample(eligible, 6))
    for seed in (903177, 342971, 20261221, 20261222):  # test, fresh, unseen, holdout
        sel = set(random.Random(seed).sample([k for k in eligible if k not in excluded], 200))
        forbidden.update(sel)
        excluded.update(sel)
    return sorted(k for k, v in photos.items() if k not in forbidden and len(v) >= 2)


def main():
    table = pq.read_table(Path("build/eval/datasets/dogfacenet.parquet"))
    photos = defaultdict(list)
    for i, label in enumerate(table["label"].to_pylist()):
        photos[label].append(i)
    train_dogs = disjoint_training_dogs(photos)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    model = ort.InferenceSession(
        "app/src/main/flagship_assets/pet_embedder_dinov2_small_int8.onnx",
        opts,
        providers=["CPUExecutionProvider"],
    )
    vecs, labels = [], []
    for k in train_dogs:
        for i in photos[k][:MAX_VIEWS_PER_DOG]:
            image = Image.open(io.BytesIO(table["image"][i].as_py()["bytes"])).convert("RGB")
            w, h = image.size
            body = extract(model, image)
            head = extract(model, image.crop((int(0.11 * w), 0, int(0.89 * w), int(0.68 * h))))
            agreement = float(body @ head)
            weight = 0.38 * 0.75 * np.clip((agreement - 0.18) / 0.44, 0.0, 1.0)
            vecs.append(unit(body * (1.0 - weight) + head * weight))
            labels.append(k)
    x = unit(np.asarray(vecs, dtype=np.float64))
    y = np.asarray(labels, dtype=np.int32)
    mu = x.mean(axis=0)
    sw = np.zeros((384, 384), dtype=np.float64)
    for u in np.unique(y):
        xi = x[y == u]
        r = xi - xi.mean(axis=0)
        sw += r.T @ r
    sw /= len(x)
    values, vectors = np.linalg.eigh(sw)
    reg = float(np.mean(values))
    directions = vectors[:, -RANK:].T * np.sqrt(values[-RANK:, None] / (values[-RANK:, None] + reg))
    payload = np.concatenate([directions.ravel(), mu]).astype("<f4")
    path = Path("app/src/main/resources/lumina/dog_metric_v1.bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.tofile(path)
    print(f"Wrote {path} ({path.stat().st_size} bytes, {len(train_dogs)} disjoint dogs, {len(x)} images)")


if __name__ == "__main__":
    main()
