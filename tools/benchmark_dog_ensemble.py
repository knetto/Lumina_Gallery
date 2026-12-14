"""Single whole-image second opinion on the fixed 200-dog fresh cohort."""
import argparse
import csv
import io
import time
from collections import defaultdict

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image

from benchmark_pet_views import select_dogs, unit


def extract_base():
    table = pq.read_table('build/eval/datasets/dogfacenet.parquet')
    photos = defaultdict(list)
    for i, label in enumerate(table['label'].to_pylist()):
        photos[label].append(i)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    model = ort.InferenceSession('build/eval/models/dinov2_base_int8.onnx', opts, providers=['CPUExecutionProvider'])
    vectors = []
    start = time.perf_counter()
    for label in select_dogs(photos, fresh=True):
        for i in photos[label][:4]:
            image = Image.open(io.BytesIO(table['image'][i].as_py()['bytes'])).convert('RGB')
            assert image.size == (224, 224)
            x = (np.asarray(image) / 255. - [.485, .456, .406]) / [.229, .224, .225]
            tensor = x.transpose(2, 0, 1)[None].astype(np.float32)
            cls = model.run(None, {model.get_inputs()[0].name: tensor})[0][0, 0]
            vectors.append(unit(cls - cls.mean()))
        if len(vectors) % 100 == 0:
            print(len(vectors), time.perf_counter()-start, flush=True)
    np.array(vectors, dtype='<f4').tofile('build/dog-base.f32')


def load_replay(name):
    path = 'build/' + name + '.f32'
    scores = np.fromfile(path + '.scores', dtype='<f4').reshape(800, 200)
    with open(path + '.audit.csv', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [(int(r['view']), int(r['dog'])) for r in rows] == list(map(lambda i: divmod(i, 200), range(800)))
    def decisions(key):
        return np.array([int(r[key]) if r[key] else -1 for r in rows])
    return scores, decisions('accepted'), decisions('absentAccepted')


def compare():
    a, first, blocked = load_replay('fresh')
    b, second, blocked_second = load_replay('dog-base')
    truth = np.arange(len(a)) % 200
    for name, scores in [('Small', a), ('Base', b), ('Equal average', (a+b)/2)]:
        print(name, 'ranked first', (scores.argmax(1) == truth).sum())

    def report(name, predicted, absent):
        print(name, 'correct, wrong, skipped, wrong when blocked',
              (predicted == truth).sum(), ((predicted >= 0) & (predicted != truth)).sum(),
              (predicted < 0).sum(), (absent >= 0).sum())

    report('Small', first, blocked)
    report('Base', second, blocked_second)
    report('Both accept same profile', np.where(first == second, first, -1),
           np.where(blocked == blocked_second, blocked, -1))
    # No true labels participate in the decision. In the blocked trial each model
    # must choose among the 199 other profiles.
    def retry(scores, original, alternate):
        return np.where((original < 0) & (scores.argmax(1) == alternate), alternate, original)
    without_true = a.copy()
    without_true[np.arange(len(a)), truth] = -np.inf
    report('Retry skips if Base accepts Small leader', retry(a, first, second),
           retry(without_true, blocked, blocked_second))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    if parser.parse_args().compare:
        compare()
    else:
        extract_base()
