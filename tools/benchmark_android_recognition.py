"""Run labeled fixtures through the installed debug APK and its androidTest APK.

python tools/benchmark_android_recognition.py --adb <adb.exe> --serial emulator-5554
Uses the WIDER FACE, COCO and FASSEG archives used by the desktop benchmarks.
"""
import argparse
import base64
import hashlib
import io
import json
import random
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from benchmark_face_detection import annotations, measure, overlap
from benchmark_subject_outlines import mask_iou, polygon


def fixtures(data, seed=23, per_category=3):
    rng = random.Random(seed)
    with zipfile.ZipFile(data/'WIDER_val.zip') as archive:
        groups = [(p, b) for p,b,ignore in annotations(data)
                  if 2 <= len(b) <= 5 and not len(ignore) and np.min(b[:,2:]-b[:,:2]) >= 60]
        for i, (name, boxes) in enumerate(rng.sample(groups, per_category+1)):
            image = Image.open(archive.open('WIDER_val/images/'+name)).convert('RGB')
            norm = boxes/np.array(list(image.size)*2)
            if i % 2:
                image = image.transpose(Image.Transpose.ROTATE_90)
                norm = np.column_stack((norm[:,1], 1-norm[:,2], norm[:,3], 1-norm[:,0]))
            yield f'group-{i}', image, 'face', [(box, None) for box in norm]
    with zipfile.ZipFile(data/'fasseg.zip') as archive:
        names = [n for n in archive.namelist() if '/V2/Test_Labels/' in n and n.endswith('.bmp')]
        for i, name in enumerate(rng.sample(sorted(names), per_category+1)):
            image = Image.open(archive.open(name.replace('Test_Labels','Test_RGB'))).convert('RGB')
            colors = np.asarray(Image.open(archive.open(name)).convert('RGB'))
            truth = (colors[:,:,1]>128) | (colors[:,:,2]>128)
            yield f'portrait-{i}', image, 'face', [(None, truth)]
    with zipfile.ZipFile(data/'coco-instances.zip') as archive:
        dataset = json.loads(archive.read('annotations/instances_val2017.json'))
    by_id = {}
    for ann in dataset['annotations']:
        by_id.setdefault(ann['image_id'], []).append(ann)
    with zipfile.ZipFile(data/'coco-val.zip') as archive:
        for cat, kind in [(17,'cat'),(18,'dog'),(16,'bird'),(0,'background')]:
            candidates = []
            for im in dataset['images']:
                anns = by_id.get(im['id'], [])
                if cat:
                    pets = [a for a in anns if a['category_id'] in (16,17,18)]
                    if len(pets) != 1 or pets[0]['category_id'] != cat or pets[0]['iscrowd']:
                        continue
                    if pets[0]['area'] < .055*im['width']*im['height']:
                        continue
                elif not anns or any(a['category_id'] == 1 or 16 <= a['category_id'] <= 25 for a in anns):
                    continue
                candidates.append(im)
            for i, im in enumerate(rng.sample(candidates, per_category)):
                image = Image.open(archive.open('val2017/'+im['file_name'])).convert('RGB')
                expected = []
                if cat:
                    a = next(a for a in by_id[im['id']] if a['category_id'] == cat)
                    truth = np.zeros((image.height,image.width),bool)
                    for part in a['segmentation']:
                        truth |= polygon(image.size,np.asarray(part).reshape(-1,2))
                    x,y,w,h = a['bbox']
                    expected.append((np.array([x,y,x+w,y+h]) / np.array(list(image.size)*2),truth))
                yield f'{kind}-{i}', image, 'pet' if cat else 'background', expected


def population(data, corpus, seed, start, limit):
    rng = random.Random(seed)
    if corpus in ('wider', 'drivers', 'groups'):
        records = list(annotations(data))
        if corpus == 'drivers':
            records = [(name, boxes, ignored) for name, boxes, ignored in records
                       if name.startswith('59--people--driving--car/') and len(boxes) and not len(ignored)
                       and np.min(boxes[:, 3] - boxes[:, 1]) >= 32]
        if corpus == 'groups':
            small = [record for record in records if 2 <= len(record[1]) <= 6]
            crowded = [record for record in records if 7 <= len(record[1]) <= 24]
            rng.shuffle(small)
            rng.shuffle(crowded)
            records = [record for pair in zip(small, crowded) for record in pair]
        else:
            rng.shuffle(records)
        with zipfile.ZipFile(data/'WIDER_val.zip') as archive:
            for number, (name, boxes, ignored) in enumerate(records[start:start+limit], start):
                image = Image.open(archive.open('WIDER_val/images/'+name)).convert('RGB')
                image.info.update(source=name, ignored=ignored)
                yield f'{corpus}-{number:04}', image, 'face', [(b / np.array(image.size*2), None) for b in boxes]
    else:
        with zipfile.ZipFile(data/'coco-instances.zip') as archive:
            dataset = json.loads(archive.read('annotations/instances_val2017.json'))
        people = {a['image_id'] for a in dataset['annotations'] if a['category_id'] == 1}
        records = [im['file_name'] for im in dataset['images'] if im['id'] not in people]
        rng.shuffle(records)
        with zipfile.ZipFile(data/'coco-val.zip') as archive:
            for number, name in enumerate(records[start:start+limit], start):
                image = Image.open(archive.open('val2017/'+name)).convert('RGB')
                image.info['source'] = name
                yield f'background-{number:04}', image, 'no-person', []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adb', required=True)
    parser.add_argument('--serial', required=True)
    parser.add_argument('--data', type=Path, default=Path('build'))
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--per-category', type=int, default=3, choices=range(1, 50), metavar='1..49')
    parser.add_argument('--population', choices=['fixtures', 'wider', 'drivers', 'groups', 'background'], default='fixtures')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=32)
    parser.add_argument('--indices', type=int, nargs='+', help='Only run these absolute population indices within the slice')
    parser.add_argument('--bundled-only', action='store_true', help='Run using the models shipped in the APK')
    parser.add_argument('--skip-outlines', action='store_true', help='Score the saved boxes without extracting contours')
    parser.add_argument('--trace', action='store_true', help='Save the app detector and rejection trace')
    parser.add_argument('--run-label', help='Distinguish results from different installed app builds')
    args = parser.parse_args()
    if not args.serial.startswith('emulator-'):
        parser.error('Choose an emulator serial')
    if args.run_label and (not args.run_label.isascii() or
                           not all(c.isalnum() or c in '-_' for c in args.run_label)):
        parser.error('--run-label must contain only ASCII letters, digits, hyphens or underscores')
    package = 'com.luminagallery.drive.debug'
    base = [args.adb, '-s', args.serial]
    root = 'cache/shared_media/recognition-benchmark'
    def shell(command, payload=None):
        return subprocess.run(base+['shell','-T',command], input=payload, stdout=subprocess.PIPE,
                              check=True).stdout
    shell(f'run-as {package} mkdir -p {root}')
    references = {}
    fixture_hashes = {}
    images = (fixtures(args.data, args.seed, args.per_category) if args.population == 'fixtures' else
              population(args.data, args.population, args.seed, args.start, args.limit))
    if args.indices:
        selected = set(args.indices)
        if args.population == 'fixtures' or not selected.issubset(range(args.start, args.start + args.limit)):
            parser.error('--indices requires a population and indices inside the requested slice')
        images = (row for i, row in enumerate(images, args.start) if i in selected)
    for stem,image,kind,expected in images:
        name = stem+'.jpg'
        buf = io.BytesIO()
        image.save(buf,'JPEG',quality=95)
        payload = buf.getvalue()
        remote = f'{root}/{name}'
        shell(f"run-as {package} sh -c 'base64 -d > {remote}'", base64.b64encode(payload))
        digest = shell(f'run-as {package} sha256sum {remote}').decode().split()[0]
        if digest != hashlib.sha256(payload).hexdigest():
            raise RuntimeError(f'Fixture transfer failed for {name}')
        fixture_hashes[name] = digest
        references[name] = (image.size,kind,expected,image.info.get('source', name),
                            image.info.get('ignored', np.empty((0,4))))
    if not references:
        parser.error('No fixtures match the requested range')
    filenames = ','.join(references)
    run = (f'{args.seed}-{args.per_category}' if args.population == 'fixtures' else
           f'{args.population}-{args.seed}-{args.start}-{args.limit}')
    if args.bundled_only:
        run += '-bundled'
    if args.indices:
        if len(references) != len(selected):
            parser.error('Some indices exceed the available population')
        ids = ','.join(map(str, sorted(selected)))
        run += '-subset-' + hashlib.sha256(ids.encode('ascii')).hexdigest()[:8]
    if args.run_label:
        run += '-' + args.run_label
    remote_result = f'results-{run}.jsonl'
    flags = ' '.join(f'-e {name} true' for name, enabled in (
        ('bundledOnly', args.bundled_only), ('skipOutlines', args.skip_outlines), ('trace', args.trace)
    ) if enabled)
    print(f'Running {len(references)} photos in {run}', flush=True)
    instrumentation = shell(f'am instrument -w -r -e fixtures {filenames} -e results {remote_result} {flags} '
                            +package+'.test/com.luminagallery.drive.RecognitionBenchmark').decode()
    print(instrumentation, flush=True)
    if 'INSTRUMENTATION_CODE: -1' not in instrumentation:
        raise RuntimeError('Android scan did not complete')
    raw = shell(f'run-as {package} cat {root}/{remote_result}')
    results = list(map(json.loads, raw.splitlines()))
    if len(results) != len(references) or {r['file'] for r in results} != set(references):
        raise RuntimeError('Android results do not cover the staged photos')
    for row in results:
        row['source'] = references[row['file']][3]
    with (args.data/f'android-recognition-{run}.jsonl').open('w', encoding='utf-8') as output:
        for row in results:
            print(json.dumps(row, separators=(',', ':')), file=output)
    errors = [row['file'] for row in results if row.get('error')]
    if errors:
        raise RuntimeError(f'Android scan failed for {errors}. See the saved JSONL for details.')
    scores = []
    for row in results:
        size, kind, expected, source, ignored = references[row['file']]
        hits = [s for s in row['subjects'] if kind == 'background' or s['pet'] == (kind == 'pet')]
        if args.population != 'fixtures':
            scale = np.array(size*2)
            targets = np.array([b for b,_ in expected]).reshape(-1,4) * scale
            predictions = [np.array(s['box'])*scale for s in hits]
            counts = measure(predictions, targets, ignored)
            print(row['file'], source, 'TP FP FN', *counts[:3], 'targets by height', *counts[6:])
            scores.append({
                'file': row['file'],
                'source': source,
                'size': size,
                'image_sha256': fixture_hashes[row['file']],
                'target_boxes': targets.tolist(),
                'ignored_boxes': ignored.tolist(),
                'matched': int(counts[0]),
                'unmatched': int(counts[1]),
                'missed': int(counts[2]),
                'matched_by_height': counts[3:6].tolist(),
                'targets_by_height': counts[6:9].tolist(),
                'human_boxes': sum(not s['pet'] for s in row['subjects']),
                'pet_boxes': sum(s['pet'] for s in row['subjects']),
            })
            continue
        available = list(hits)
        matches, masks = 0, []
        for box,mask in expected:
            if not available:
                break
            scores = overlap(box,np.array([a['box'] for a in available])) if box is not None else np.ones(len(available))
            j = scores.argmax()
            if scores[j] < .5:
                continue
            hit = available.pop(j)
            matches += 1
            if mask is not None:
                pts = hit['outline']
                masks.append(round(float(mask_iou(polygon(size,np.asarray(pts)*size),mask)),3) if pts else 0)
        print(row['file'], 'expected',len(expected),'matched',matches,'extra',len(available),'mask IoU',masks)
    if args.population != 'fixtures':
        with (args.data/f'android-recognition-{run}-score.json').open('w', encoding='utf-8') as output:
            json.dump(scores, output, indent=2)
        shell(f'run-as {package} rm ' + ' '.join(f'{root}/{name}' for name in references))
    print('Completed', len(results), 'photos', flush=True)


if __name__ == '__main__':
    main()
