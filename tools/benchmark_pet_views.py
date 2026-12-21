"""Desktop ablation of unmasked DINOv2 view fusion on aligned DogFaceNet crops.

Measures individual retrieval only. Excludes the paired Android cohort by identity.
No detection, masks, colour correction, patch pooling, or profile thresholds here.
"""
import argparse
import io
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def extract(model, image):
    w, h = image.size
    ratio = 224 / max(w, h)
    rw, rh = round(w * ratio), round(h * ratio)
    frame = Image.new("RGB", (224, 224), (124, 116, 104))
    frame.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), ((224 - rw) // 2, (224 - rh) // 2))
    x = (np.asarray(frame) / 255. - [.485, .456, .406]) / [.229, .224, .225]
    pair = np.stack([x, x[:, ::-1]]).transpose(0, 3, 1, 2).astype(np.float32)
    cls = model.run(None, {model.get_inputs()[0].name: pair})[0][:, 0]
    return unit(unit(cls - cls.mean(axis=1, keepdims=True)).sum(axis=0))


def evaluate(vec, ids):
    similarity = vec @ vec.T
    np.fill_diagonal(similarity, -np.inf)
    correct = ids[similarity.argmax(axis=1)] == ids
    i, j = np.triu_indices(len(ids), 1)
    same = ids[i] == ids[j]
    scores = similarity[i, j]
    threshold = np.quantile(scores[~same], .99)
    print('rank-1', int(correct.sum()), '/', len(ids), 'same pairs above 99th percentile of different pairs',
          (scores[same] > threshold).sum(), '/', same.sum(), 'different pairs', (~same).sum())
    return correct


def profiles(vectors):
    """Leave one view out of each known profile. No colour, negative or context evidence."""
    dogs = vectors.reshape(-1, 4, vectors.shape[-1])
    totals = np.zeros((2, 4), dtype=int)
    for view in range(4):
        queries = dogs[:, view]
        gallery = np.delete(dogs, view, axis=1)
        closest = (queries @ gallery.reshape(-1, vectors.shape[-1]).T).reshape(len(dogs), -1, 3).max(axis=2)
        center = queries @ unit(gallery.sum(axis=1)).T
        adjusted = closest + np.clip(.75 * (center - closest - .015), -.04, .04)
        for i, scores in enumerate((closest, adjusted)):
            winner = scores.argmax(axis=1)
            expected = np.arange(len(dogs))
            right = winner == expected
            best = scores[expected, winner]
            margin = best - np.partition(scores, -2, axis=1)[:, -2]
            accepted = (best >= .66) & (margin > 0) & ((margin >= .045) | (closest[expected, winner] >= .87))
            totals[i] += [right.sum(), (right & accepted).sum(), (~right & accepted).sum(), (~accepted).sum()]
    print('closest vs adjusted: rank-1, correct accepted, wrong accepted, abstained', totals)


def select_dogs(photos, validation=False, fresh=False, unseen=False, holdout=False):
    eligible = sorted(k for k in photos if len(photos[k]) >= 4)
    excluded = set(random.Random(614037).sample(eligible, 6))
    selected = random.Random(801604).sample([k for k in eligible if k not in excluded], 200)
    if validation or fresh or unseen or holdout:
        excluded.update(selected)
        excluded.update(random.Random(614039).sample(eligible, 6))
        selected = random.Random(903177).sample([k for k in eligible if k not in excluded], 200)
    if fresh or unseen or holdout:
        excluded.update(selected)
        selected = random.Random(342971).sample([k for k in eligible if k not in excluded], 200)
    if unseen or holdout:
        excluded.update(selected)
        selected = random.Random(20261221).sample([k for k in eligible if k not in excluded], 200)
    if holdout:
        excluded.update(selected)
        selected = random.Random(20261222).sample([k for k in eligible if k not in excluded], 200)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group()
    split.add_argument('--validation', action='store_true')
    split.add_argument('--fresh', action='store_true')
    split.add_argument('--unseen', action='store_true', help='Exclude the development, validation and fresh cohorts')
    split.add_argument('--holdout', action='store_true', help='Reserve 200 additional dogs outside all four cohorts')
    parser.add_argument('--export', type=Path, help='Write float32 visual features for PetProfileReplay.java')
    args = parser.parse_args()
    table = pq.read_table(Path('build/eval/datasets/dogfacenet.parquet'))
    photos = defaultdict(list)
    for i, label in enumerate(table['label'].to_pylist()):
        photos[label].append(i)
    selected = select_dogs(photos, args.validation, args.fresh, args.unseen, args.holdout)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    model = ort.InferenceSession('app/src/main/flagship_assets/pet_embedder_dinov2_small_int8.onnx',
                                 opts, providers=['CPUExecutionProvider'])
    body, head = [], []
    for k in selected:
        for i in photos[k][:4]:
            image = Image.open(io.BytesIO(table['image'][i].as_py()['bytes'])).convert('RGB')
            w, h = image.size
            assert w == h == 224
            body.append(extract(model, image))
            head.append(extract(model, image.crop((int(.11*w), 0, int(.89*w), int(.68*h)))))
        if len(body) % 100 == 0:
            print(len(body), 'processed', flush=True)
    body, head = np.array(body), np.array(head)
    ids = np.repeat(selected, 4)
    agreement = (body * head).sum(axis=1, keepdims=True)
    weight = .38 * .75 * np.clip((agreement - .18) / .44, 0, 1)
    print('Fixed 38%')
    old = evaluate(unit(body * .62 + head * .38), ids)
    print('Adaptive unmasked')
    new = evaluate(unit(body * (1 - weight) + head * weight), ids)
    print('rank-1 wins', (new & ~old).sum(), 'losses', (old & ~new).sum())
    print('Whole crop alone')
    evaluate(body, ids)
    vectors = unit(body * (1 - weight) + head * weight)
    profiles(vectors)
    if args.export:
        vectors.astype('<f4').tofile(args.export)


if __name__ == '__main__':
    main()
