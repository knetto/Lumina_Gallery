"""Host checks of the bundled outline models against manually labeled pixels.

Run python tools/benchmark_subject_outlines.py face or pet from the repo root.
Use the dependencies and COCO zip files from benchmark_face_detection.py. For faces,
put the massimomauro/FASSEG-dataset master archive in build/fasseg.zip.
"""
import argparse
import glob
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ai_edge_litert.interpreter import Interpreter
from benchmark_face_detection import Models, letterbox, overlap

ASSETS = Path('app/src/main/assets')


def interpreter(name):
    model = Interpreter(model_path=str(ASSETS / name), num_threads=2)
    model.allocate_tensors()
    return model


def mask_iou(pred, truth):
    return np.count_nonzero(pred & truth) / max(1, np.count_nonzero(pred | truth))


def polygon(size, pts):
    mask = Image.new('1', size)
    ImageDraw.Draw(mask).polygon([tuple(p) for p in pts], fill=1)
    return np.asarray(mask)


def report(group, scores):
    values = np.asarray(scores)
    print(group, 'targets', len(scores), 'nonempty matches', np.count_nonzero(values),
          'mean mask IoU (miss = 0)', round(float(np.mean(values)), 4),
          'IoU >= .75', np.count_nonzero(values >= .75))


def face(data):
    detector = Models(ASSETS)
    with zipfile.ZipFile(data/'fasseg.zip') as archive:
        for split, labels in [('V2', 'Test_Labels'), ('V3', 'Test_labels')]:
            scores = []
            unregistered = 0
            for label_name in sorted(archive.namelist()):
                if f'/{split}/{labels}/' not in label_name or not label_name.lower().endswith('.bmp'):
                    continue
                name = label_name.replace(labels, 'Test_RGB')
                image = Image.open(archive.open(name)).convert('RGB')
                colors = np.asarray(Image.open(archive.open(label_name)).convert('RGB'))
                if colors.shape[:2] != (image.height, image.width):
                    unregistered += 1
                    continue
                # FASSEG red background, dark red hair. Yellow skin includes visible neck/ears.
                truth = (colors[:, :, 1] > 128) | (colors[:, :, 2] > 128)
                boxes = detector.portrait_scale(image, detector.new(image))
                score = 0
                if boxes:
                    outline = detector.outline(image, boxes[0])
                    if outline is not None:
                        score = mask_iou(polygon(image.size, outline), truth)
                scores.append(score)
            report(split, scores)
            print('Different source/mask dimensions (excluded)', unregistered)


def pet(data, flagship=False):
    model = interpreter(ASSETS.resolve().parent / 'flagship_assets/yolo11m-seg-int8.tflite'
                        if flagship else 'yolo11s-seg-int8.tflite')
    with zipfile.ZipFile(data/'coco-instances.zip') as z:
        coco = json.loads(z.read('annotations/instances_val2017.json'))
    by_image = defaultdict(list)
    categories = {16:'bird', 17:'cat', 18:'dog'}
    for ann in coco['annotations']:
        if ann['category_id'] in categories and not ann['iscrowd']:
            by_image[ann['image_id']].append(ann)
    scores = defaultdict(list)
    unmatched = defaultdict(int)
    with zipfile.ZipFile(data/'coco-val.zip') as z:
        for info in coco['images']:
            annotations = by_image.get(info['id'])
            if not annotations:
                continue
            image = Image.open(io.BytesIO(z.read('val2017/'+info['file_name']))).convert('RGB')
            frame, offset, scale = letterbox(image, 640)
            x, y = offset[:2]
            w, h = np.rint(np.asarray(image.size)/scale[:2]).astype(int)
            frame[:y] = frame[y+h:] = 114
            frame[:,:x] = frame[:,x+w:] = 114
            model.set_tensor(model.get_input_details()[0]['index'], frame[None])
            model.invoke()
            tensors = {}
            for out in model.get_output_details():
                quant, zero = out['quantization']
                tensors[tuple(out['shape'][1:])] = (model.get_tensor(out['index'])[0].astype('float32')-zero)*quant
            rect, classes = tensors[(4,8400)].T, tensors[(80,8400)]
            anchors = np.column_stack((rect[:,:2]-rect[:,2:]/2, rect[:,:2]+rect[:,2:]/2))
            boxes = np.clip((anchors*640-offset)*scale, 0, list(image.size)*2)
            for cat in sorted({a['category_id'] for a in annotations}):
                group = [a for a in annotations if a['category_id'] == cat]
                truth_boxes = np.array([a['bbox'] for a in group])
                truth_boxes[:,2:] += truth_boxes[:,:2]
                # Map COCO dataset category IDs to contiguous model classes (bird=14).
                confidence = classes[cat-2]
                ix = np.flatnonzero(confidence >= .22)
                ix = ix[np.argsort(-confidence[ix])]
                matched = set()
                while len(ix):
                    best = ix[0]
                    ix = ix[1:][overlap(boxes[best], boxes[ix[1:]]) < .48]
                    ious = overlap(boxes[best], truth_boxes)
                    for j in matched:
                        ious[j] = -1
                    j = int(np.argmax(ious))
                    if ious[j] < .5:
                        unmatched[cat] += 1
                        continue
                    matched.add(j)
                    proto = tensors[(160,160,32)] @ tensors[(32,8400)][:,best]
                    logits = Image.fromarray(proto).resize((640,640), Image.Resampling.BILINEAR)
                    logits = logits.crop((x,y,x+w,y+h)).resize(image.size, Image.Resampling.BILINEAR)
                    predicted = np.zeros((image.height,image.width), dtype=bool)
                    l,t,r,b = np.rint(boxes[best]).astype(int)
                    predicted[t:b,l:r] = np.asarray(logits)[t:b,l:r] >= np.log(.48/.52)
                    truth = np.zeros_like(predicted)
                    for part in group[j]['segmentation']:
                        truth |= polygon(image.size, np.asarray(part).reshape(-1,2))
                    scores[cat].append(mask_iou(predicted, truth))
                scores[cat].extend([0.] * (len(group)-len(matched)))
    for cat, values in sorted(scores.items()):
        report(categories[cat], values)
        print('Unmatched boxes on photos labeled with this species', unmatched[cat])
    print('Distinct COCO images',len(by_image))


def saved_pet_outlines(data, result_pattern):
    """Compare final viewer outlines and saved boxes to COCO instance annotations."""
    with zipfile.ZipFile(data/'coco-instances.zip') as archive:
        coco = json.loads(archive.read('annotations/instances_val2017.json'))
    images = {im['file_name']: im for im in coco['images']}
    species = {16: 'bird', 17: 'cat', 18: 'dog'}
    animals = defaultdict(list)
    for ann in coco['annotations']:
        if ann['category_id'] in species:
            animals[ann['image_id']].append(ann)
    scores = defaultdict(list)
    matches = defaultdict(int)
    visited = set()
    extra = empty = 0
    files = sorted(glob.glob(result_pattern))
    if not files:
        raise ValueError(f'No Android result files matched {result_pattern}')
    for path in files:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            source = row['source']
            if source in visited:
                raise ValueError(f'Duplicate COCO image {source}')
            visited.add(source)
            im = images[source]
            size = im['width'], im['height']
            scale = np.array(size*2)
            annotations = animals[im['id']]
            refs = [a for a in annotations if not a['iscrowd']]
            def boxes(items):
                xywh = np.asarray([a['bbox'] for a in items], dtype=float).reshape(-1, 4)
                xywh[:, 2:] += xywh[:, :2]
                return xywh
            truth = boxes(refs)
            crowd = boxes([a for a in annotations if a['iscrowd']])
            saved = [s for s in row['subjects'] if s['pet']]
            candidates = [np.asarray(s['box'])*scale for s in saved]
            pairs = sorted(((iou, i, j) for i, box in enumerate(candidates)
                            for j, iou in enumerate(overlap(box, truth)) if iou >= .5), reverse=True)
            assigned, used = {}, set()
            for _, i, j in pairs:
                if i not in used and j not in assigned:
                    assigned[j] = i
                    used.add(i)
            extra += sum(i not in used and not np.any(overlap(box, crowd) >= .5)
                         for i, box in enumerate(candidates))
            for j, ref in enumerate(refs):
                cat = species[ref['category_id']]
                score = 0.
                if j in assigned:
                    matches[cat] += 1
                    pts = saved[assigned[j]]['outline']
                    if len(pts) >= 3:
                        reference = np.zeros(size[::-1], dtype=bool)
                        for part in ref['segmentation']:
                            reference |= polygon(size, np.asarray(part).reshape(-1, 2))
                        score = mask_iou(polygon(size, np.asarray(pts)*size), reference)
                    else:
                        empty += 1
                scores[cat].append(score)
    print('COCO photos', len(visited), 'unmatched pet boxes', extra, 'matched boxes without outline', empty)
    for name in species.values():
        if scores[name]:
            print(name, 'matched boxes', matches[name])
            report(name, scores[name])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subject', choices=['face','pet'])
    parser.add_argument('--data', type=Path, default=Path('build'))
    parser.add_argument('--android-results', help='Glob of COCO background JSONL batches for scoring saved pet outlines')
    parser.add_argument('--flagship', action='store_true', help='Use YOLO11m for the host pet benchmark')
    args = parser.parse_args()
    if args.flagship and (args.subject != 'pet' or args.android_results):
        parser.error('--flagship requires the host pet benchmark')
    if args.android_results:
        if args.subject != 'pet':
            parser.error('--android-results requires pet')
        saved_pet_outlines(args.data, args.android_results)
    elif args.subject == 'pet':
        pet(args.data, args.flagship)
    else:
        face(args.data)
