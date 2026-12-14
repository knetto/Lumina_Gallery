"""Paired Android recognition check on public datasets already cached under build/.

Each run uses one new, empty Room database. No selection by model output. Rows
measure online decisions when saved, before a later library consolidation.
"""
import argparse
import base64
import csv
import hashlib
import io
import itertools
import json
import random
import re
import subprocess
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from benchmark_android_recognition import annotations, fixtures, measure, overlap


def candidate_ceiling(trace, size, targets):
    """Maximum one-to-one matches possible by selecting a subset of unmodified proposals."""
    edges = []
    for line in trace:
        match = re.fullmatch(r'CANDIDATE idx=\d+ box=(\[.*\])', line)
        if match:
            box = np.array(json.loads(match[1])) * (list(size) * 2)
            edges.append(np.flatnonzero(overlap(box, targets) >= .50))
    owner = {}

    def assign(proposal, seen):
        for target in edges[proposal]:
            if target not in seen:
                seen.add(target)
                if target not in owner or assign(owner[target], seen):
                    owner[target] = proposal
                    return True
        return False

    return sum(assign(i, set()) for i in range(len(edges)))


def role_ceilings(paths):
    from score_group_roles import SCENES, read_run
    hashes = {}
    for path in paths:
        rows = read_run(path)
        reached = [0, 0]
        totals = [0, 0]
        for i, (folder, wanted, unwanted) in SCENES.items():
            ref, row = rows[f'groups-{i:04}.jpg']
            if not ref['source'].startswith(folder + '/') or hashes.setdefault(i, ref['image_sha256']) != ref['image_sha256']:
                raise ValueError(f'Wrong scene or mismatched bytes for {i}')
            for col, indices in enumerate((wanted, unwanted)):
                targets = np.array(ref['target_boxes'])[list(indices)]
                totals[col] += len(targets)
                reached[col] += candidate_ceiling(row['trace'], ref['size'], targets)
        print(path.name, 'wanted', reached[0], '/', totals[0], 'unwanted', reached[1], '/', totals[1])


def samples(folder, seed):
    import pyarrow.parquet as pq
    records = [(p, b, ign) for p, b, ign in annotations(folder)
               if ('--Group/' in p or '--Family_Group/' in p) and 2 <= len(b) <= 14
               and np.min(b[:, 2:] - b[:, :2]) >= 26]
    with zipfile.ZipFile(folder / 'WIDER_val.zip') as archive:
        for i, (name, boxes, ignored) in enumerate(random.Random(seed).sample(records, 12)):
            data = archive.read('WIDER_val/images/' + name)
            yield 'group', name, data, boxes.tolist(), ignored.tolist()
    for name, image, _, expected in fixtures(folder, seed, 6):
        kind = name.split('-')[0]
        if kind not in ('cat', 'dog', 'background'):
            continue
        out = io.BytesIO()
        image.save(out, 'JPEG', quality=95)
        yield kind, name, out.getvalue(), [(box * (image.size * 2)).tolist() for box, _ in expected], []
    table = pq.read_table(folder / 'eval/datasets/dogfacenet.parquet')
    ids = defaultdict(list)
    for i, label in enumerate(table['label'].to_pylist()):
        ids[label].append(i)
    chosen = random.Random(seed).sample(sorted(k for k in ids if len(ids[k]) >= 4), 6)
    for view in range(4):
        for label in chosen:
            data = table['image'][ids[label][view]].as_py()['bytes']
            yield 'identity', str(label), data, [], []


def run(args):
    if not args.serial.startswith('emulator-') or not args.run.isalnum():
        raise ValueError('Use an emulator and an alphanumeric run label')
    def shell(command, payload=None):
        return subprocess.check_output([args.adb, '-s', args.serial, 'shell', '-T', command], input=payload)

    pkg = 'com.luminagallery.drive.debug'
    root = 'cache/shared_media/recognition-benchmark'
    remote = 'paired-' + args.run + '.jsonl'
    shell(f'run-as {pkg} mkdir -p {root}')
    records = {}
    seen = defaultdict(int)
    for i, (kind, source, data, truth, ignored) in enumerate(samples(Path('build'), args.seed)):
        if args.timing:
            if kind == 'identity':
                break
            seen[kind] += 1
            if seen[kind] > 2:
                continue
        name = f'paired-{i:03}.jpg'
        digest = hashlib.sha256(data).hexdigest()
        shell(f"run-as {pkg} sh -c 'base64 -d > {root}/{name}'", base64.b64encode(data))
        if shell(f'run-as {pkg} sha256sum {root}/{name}').decode().split()[0] != digest:
            raise RuntimeError(name)
        records[name] = dict(kind=kind, source=source, sha=digest, truth=truth, ignored=ignored,
                             size=Image.open(io.BytesIO(data)).size)
    if len(records) != (8 if args.timing else 54):
        raise ValueError(f'Unexpected number of inputs: {len(records)}')
    print('Staged', len(records), 'photos', flush=True)
    start = time.monotonic()
    result = shell(f"am instrument -w -r -e fixtures {','.join(records)} -e results {remote} "
                   f"-e skipOutlines true -e trace true {pkg}.test/com.luminagallery.drive.RecognitionBenchmark")
    seconds = time.monotonic() - start
    if b'INSTRUMENTATION_CODE: -1' not in result:
        raise RuntimeError(result)
    rows = list(map(json.loads, shell(f'run-as {pkg} cat {root}/{remote}').splitlines()))
    if [r['file'] for r in rows] != list(records) or any(r.get('error') for r in rows):
        raise RuntimeError('Incomplete run or fixture errors')
    with args.output.open('x') as out:
        json.dump(dict(inputs=records, rows=rows, seconds=seconds, timing=args.timing), out)
    shell(f'run-as {pkg} rm ' + ' '.join(f'{root}/{name}' for name in records))
    print('Finished', args.output, flush=True)


def score(path, details):
    data = json.loads(path.read_text())
    counts = defaultdict(lambda: np.zeros(3, dtype=int))
    pets = []
    clusters = {}
    ceiling = 0
    if [r['file'] for r in data['rows']] != list(data['inputs']) or any(r.get('error') for r in data['rows']):
        raise ValueError('Missing, reordered, or failed fixtures')
    for row in data['rows']:
        ref = data['inputs'][row['file']]
        kind = ref['kind']
        hits = row['subjects']
        record = dict(file=row['file'], source=ref['source'], sha256=ref['sha'], kind=kind,
                      targets=len(ref['truth']) if kind != 'identity' else '')
        details.append(record)
        if kind == 'identity':
            dogs = [h.get('personId') for h in hits if h.get('kind') == 'PET_DOG']
            pid = dogs[0] if len(dogs) == 1 else None
            pets.append((ref['source'], pid))
            record.update(dog_count=len(dogs), dog_cluster=clusters.setdefault(pid, len(clusters) + 1) if pid else '')
        elif kind == 'background':
            counts[kind][1] += len(hits)
            record['fp'] = len(hits)
        else:
            if kind == 'group':
                limit = candidate_ceiling(row['trace'], ref['size'], np.array(ref['truth']))
                ceiling += limit
                record['reachable'] = limit
            for label in ([kind, 'linked'] if kind == 'group' else [kind]):
                boxes = [np.array(h['box']) * (ref['size'] * 2) for h in hits
                         if (h.get('kind') == 'PET_' + kind.upper() if kind != 'group'
                             else not h['pet'] and (label != 'linked' or h.get('personId')))]
                result = measure(boxes, np.array(ref['truth']), np.array(ref['ignored']).reshape(-1, 4))[:3]
                counts[label] += result
                if label == 'linked':
                    record.update(linked_tp=result[0], linked_fp=result[1])
                else:
                    record.update(tp=result[0], fp=result[1], fn=result[2])
    pair_ceiling = 0
    for (a, x), (b, y) in itertools.combinations(pets, 2):
        if a == b and x and y:
            pair_ceiling += 1
        if x and x == y:
            counts['dog pairs'][int(a != b)] += 1
        elif a == b:
            counts['dog pairs'][2] += 1
    print(path, round(data['seconds'], 1), 'seconds', sum(bool(x) for _, x in pets), 'dogs linked')
    for kind, values in counts.items():
        print(kind, 'TP FP FN', *values)
    print('Group targets reachable with unmodified candidate boxes', ceiling,
          'of', counts['group'][0] + counts['group'][2])
    if pets:
        print('Same-dog pairs', sum(a == b for (a, _), (b, _) in itertools.combinations(pets, 2)),
              'different-dog pairs', sum(a != b for (a, _), (b, _) in itertools.combinations(pets, 2)),
              'same-dog pairs with both endpoints assigned', pair_ceiling)
    return data['inputs']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adb')
    parser.add_argument('--serial')
    parser.add_argument('--run')
    parser.add_argument('--seed', type=int, default=614037)
    parser.add_argument('--timing', action='store_true',
                        help='Short timing run only, first two group, cat, dog and background fixtures')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', type=Path, nargs=2)
    parser.add_argument('--role-ceilings', type=Path, nargs=2, help='Use two reviewed-group JSONL files')
    parser.add_argument('--csv', type=Path, help='Write paired counts with cluster IDs numbered by first appearance')
    args = parser.parse_args()
    if args.role_ceilings:
        role_ceilings(args.role_ceilings)
    elif args.compare:
        before, after = [], []
        if score(args.compare[0], before) != score(args.compare[1], after) or (
                [r['file'] for r in before] != [r['file'] for r in after]):
            raise RuntimeError('Mismatched inputs')
        if args.csv:
            keys = ['file', 'source', 'sha256', 'kind', 'targets']
            fields = ['reachable', 'tp', 'fp', 'fn', 'linked_tp', 'linked_fp', 'dog_count', 'dog_cluster']
            with args.csv.open('x', newline='', encoding='utf8') as f:
                writer = csv.writer(f, lineterminator='\n')
                writer.writerow(keys + [tag + k for tag in ('before_', 'after_') for k in fields])
                for a, b in zip(before, after):
                    writer.writerow([a[k] for k in keys] + [r.get(k, '') for r in (a, b) for k in fields])
    else:
        run(args)
