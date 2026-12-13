"""Export COCO validation image embeddings for the opt-in JVM animal search audit.

Requires numpy, pillow, onnxruntime, the downloaded flagship models and the same
two COCO archives as benchmark_android_recognition.py. No network access.
"""
import argparse
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def encode_prompts(data, models, options):
    session = ort.InferenceSession(str(models / 'siglip2_base_256_text_int8.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    with (data / 'animal-queries.tsv').open('w', encoding='utf8') as output:
        for line in (data / 'animal-prompts.tsv').read_text(encoding='utf8').splitlines():
            query, *tokens = line.split('\t')
            ids = np.asarray(tokens, dtype=np.int64).reshape(3, 64)
            vecs = session.run(['pooler_output'], {session.get_inputs()[0].name: ids})[0]
            vec = (vecs / np.linalg.norm(vecs, axis=1, keepdims=True)).mean(axis=0)
            print(query, *(vec / np.linalg.norm(vec)), sep='\t', file=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('build'))
    parser.add_argument('--models', type=Path, default=Path('app/src/main/flagship_assets'))
    parser.add_argument('--controls', type=int, default=5000)
    parser.add_argument('--text-only', action='store_true')
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    if args.text_only:
        return encode_prompts(args.data, args.models, options)
    with zipfile.ZipFile(args.data / 'coco-instances.zip') as archive:
        dataset = json.loads(archive.read('annotations/instances_val2017.json'))
    categories = defaultdict(set)
    for ann in dataset['annotations']:
        categories[ann['image_id']].add(ann['category_id'])
    # All COCO animals and teddy bears plus a fixed random sample of other scenes.
    subjects = set(range(16, 26)) | {88}
    images = sorted(dataset['images'], key=lambda row: row['id'])
    selection = [row for row in images if categories[row['id']] & subjects]
    others = [row for row in images if not categories[row['id']] & subjects]
    selection.extend(random.Random(261213).sample(others, min(len(others), args.controls)))
    model = args.models / 'siglip2_base_256_vision_int8.onnx'
    print('vision SHA256', hashlib.sha256(model.read_bytes()).hexdigest(), flush=True)
    session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
    with zipfile.ZipFile(args.data / 'coco-val.zip') as archive, \
            (args.data / 'animal-search.tsv').open('w', encoding='utf8') as output:
        for i, row in enumerate(selection, 1):
            with Image.open(archive.open('val2017/' + row['file_name'])) as im:
                resized = im.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
            pixels = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
            vec = session.run(['pooler_output'], {'pixel_values': pixels})[0][0]
            blob = np.rint(vec * (127 / np.max(np.abs(vec)))).astype(np.int8)
            labels = ','.join(map(str, sorted(categories[row['id']])))
            print(row['id'], labels, blob.tobytes().hex(), sep='\t', file=output)
            if i % 200 == 0:
                print(i, '/', len(selection), flush=True)
    print('Exported', len(selection), 'photos', flush=True)


if __name__ == '__main__':
    main()
