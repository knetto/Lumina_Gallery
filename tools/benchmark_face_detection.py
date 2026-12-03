"""Compare Lumina's full-frame neural proposal models on real annotated images.

Install ai-edge-litert, onnxruntime, numpy and pillow. Place WIDER_val.zip,
wider_face_split.zip and optionally coco-val.zip and coco-instances.zip in build/.
Run from the repo root: python tools/benchmark_face_detection.py --data build
This host benchmark does not run Android ML Kit, rescans or People clustering.
"""
import argparse
import io
import json
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, ImageOps

FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
             152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]


def letterbox(image, size):
    width, height = image.size
    scale = size / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    x, y = (size - w) // 2, (size - h) // 2
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[y:y+h, x:x+w] = image.resize((w, h), Image.Resampling.BILINEAR)
    return frame, np.array([x, y, x, y]), np.array([width/w, height/h] * 2)


def overlap(box, boxes):
    wh = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]))
    intersection = wh.prod(axis=1)
    return intersection / np.maximum(1e-8, (box[2:] - box[:2]).prod() +
                                      (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection)


def decode(boxes, scores, offset, scale, shape, threshold, weighted=False):
    boxes = np.clip((boxes - offset) * scale, 0, list(shape) * 2)
    order = np.argsort(-scores)
    if weighted:
        order = order[np.all(boxes[order, 2:] - boxes[order, :2] >= 8, axis=1)]
    kept = []
    while order.size:
        first = order[0]
        same = overlap(boxes[first], boxes[order]) >= threshold
        same[0] = True
        box = np.average(boxes[order[same]], weights=scores[order[same]], axis=0) if weighted else boxes[first]
        if weighted:  # Existing BlazeFace portrait framing in detectCandidates()
            height = box[3] - box[1]
            box[1] = max(0, box[1] - height * .10)
            box[3] = min(shape[1], box[3] + height * .08)
        kept.append(box)
        order = order[~same]
    return kept


class Models:
    def __init__(self, assets):
        self.assets = assets
        self.mesh = None
        self.blaze = Interpreter(model_path=str(assets / 'face_detection_full_range.tflite'), num_threads=2)
        self.blaze.allocate_tensors()
        self.binput = self.blaze.get_input_details()[0]['index']
        self.boutputs = {o['shape'][-1]: o['index'] for o in self.blaze.get_output_details()}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.yunet = ort.InferenceSession(str(assets / 'face_detection_yunet_2023mar.onnx'),
                                          options, providers=['CPUExecutionProvider'])
        self.output_names = [o.name for o in self.yunet.get_outputs()]

    def old(self, image):
        frame, offset, scale = letterbox(image, 192)
        self.blaze.set_tensor(self.binput, frame[None].astype('float32') / 127.5 - 1)
        self.blaze.invoke()
        logits = self.blaze.get_tensor(self.boutputs[1])[0, :, 0]
        ix = np.flatnonzero(logits >= np.log(.60/.40))
        raw = self.blaze.get_tensor(self.boutputs[16])[0, ix, :4]
        center = raw[:, :2] + (np.column_stack((ix % 48, ix // 48)) + .5) * 4
        half = np.abs(raw[:, 2:]) / 2
        return decode(np.column_stack((center-half, center+half)), 1/(1+np.exp(-logits[ix])),
                      offset, scale, image.size, .38, weighted=True)

    def new(self, image, content_size=640):
        frame, offset, scale = letterbox(image, content_size)
        if content_size < 640:
            margin = (640-content_size)//2
            padded = np.zeros((640,640,3), dtype=np.uint8)
            padded[margin:margin+content_size, margin:margin+content_size] = frame
            frame, offset = padded, offset + margin
        bgr = np.ascontiguousarray(frame[:, :, ::-1].transpose(2, 0, 1)[None], dtype='float32')
        output = dict(zip(self.output_names, self.yunet.run(None, {'input': bgr})))
        boxes, scores = [], []
        for stride in (8, 16, 32):
            cols = 640 // stride
            score = np.sqrt(np.clip(output[f'cls_{stride}'].ravel(), 0, 1) *
                            np.clip(output[f'obj_{stride}'].ravel(), 0, 1))
            ix = np.flatnonzero(score >= .85)
            raw = output[f'bbox_{stride}'][0, ix]
            center = (np.column_stack((ix % cols, ix // cols)) + raw[:, :2]) * stride
            half = np.exp(raw[:, 2:]) * (stride/2)
            boxes.append(np.column_stack((center-half, center+half)))
            scores.append(score[ix])
        return decode(np.concatenate(boxes), np.concatenate(scores), offset, scale, image.size, .30)

    def portrait_scale(self, image, full):
        result = list(full)
        if not full or any((b[2]-b[0]) >= image.width * .22 for b in full):
            for box in self.new(image, 320):
                if not result or overlap(box, np.asarray(result)).max() < .42:
                    result.append(box)
        return result

    def outline(self, image, box):
        if self.mesh is None:
            self.mesh = Interpreter(model_path=str(self.assets / 'face_landmark.tflite'), num_threads=2)
            self.mesh.allocate_tensors()
        side = max(box[2:] - box[:2]) * 1.5
        if side < 12:
            return None
        origin = (box[:2] + box[2:] - side) / 2
        crop = image.transform((192,192), Image.Transform.AFFINE,
                               (side/192, 0, origin[0], 0, side/192, origin[1]),
                               resample=Image.Resampling.BILINEAR)
        mesh = self.mesh
        mesh.set_tensor(mesh.get_input_details()[0]['index'], np.asarray(crop)[None].astype('float32')/255)
        mesh.invoke()
        points, presence = [mesh.get_tensor(o['index']) for o in mesh.get_output_details()]
        if presence.item() < np.log(9):
            return None
        outline = np.clip(points.reshape(-1,3)[FACE_OVAL,:2] * side/192 + origin, 0, image.size)
        lo, hi = outline.min(axis=0), outline.max(axis=0)
        wh = box[2:]-box[:2]
        ratio = (hi-lo)/wh
        if (np.all((ratio >= .42) & (ratio <= 1.75)) and
            np.all(np.abs((lo+hi-box[:2]-box[2:])/2) <= wh*.32) and
            overlap(box, np.r_[lo,hi][None])[0] >= .25):
            return outline
        return None

    def supplement(self, image, full, blaze):
        result = list(full)
        for box in blaze:
            if full and overlap(box, np.asarray(full)).max() >= .42:
                continue
            if self.outline(image, box) is not None:
                result.append(box)
        return result


def annotations(data):
    with zipfile.ZipFile(data / 'wider_face_split.zip') as archive:
        lines = archive.read('wider_face_split/wider_face_val_bbx_gt.txt').decode().splitlines()
    i = 0
    while i < len(lines):
        name, count = lines[i], int(lines[i+1])
        valid, ignore = [], []
        for line in lines[i+2:i+2+count]:
            x, y, w, h, _, _, _, invalid, *_ = map(int, line.split())
            if w > 0 and h > 0:
                (ignore if invalid else valid).append([x, y, x+w, y+h])
        yield name, np.array(valid).reshape(-1, 4), np.array(ignore).reshape(-1, 4)
        i += 2 + max(1, count)


def measure(predictions, truth, ignored):
    matched = np.zeros(len(truth), dtype=bool)
    fp = 0
    for box in predictions:
        scores = overlap(box, truth)
        scores[matched] = -1
        if scores.size and scores.max() >= .5:
            matched[scores.argmax()] = True
        elif not np.any(overlap(box, ignored) >= .5):
            fp += 1
    heights = truth[:, 3] - truth[:, 1]
    bins = np.digitize(heights, [32, 96])
    return np.array([matched.sum(), fp, (~matched).sum(),
                     *np.bincount(bins[matched], minlength=3), *np.bincount(bins, minlength=3)])


def zoomed(models, image, full):
    """Isolate the search tiles used for deep/group scans, independent of Android scene cues."""
    w, h = image.size
    result = list(full)
    if min(w, h) < 360:
        return result
    crowded = len(full) >= 6 and w >= 720 and h >= 480
    wide = w / h >= 1.75 and not crowded
    tw = max(240, round(w * (.42 if crowded else .48 if wide else .60)))
    th = h if wide else max(240, round(h * (.58 if crowded else .60)))
    xs = [0, (w-tw)//2, w-tw] if crowded or wide else [0, w-tw]
    ys = [0] if wide else [0, h-th]
    for y in ys:
        for x in xs:
            for local in models.new(image.crop((x, y, x+tw, y+th))):
                l, t, r, b = local
                if ((x and l <= 4) or (y and t <= 4) or
                        (x+tw < w and r >= tw-4) or (y+th < h and b >= th-4)):
                    continue
                candidate = local + [x, y, x, y]
                if not result or overlap(candidate, np.asarray(result)).max() < .42:
                    result.append(candidate)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('build'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--start', type=int, default=0, help='First image index for running in batches')
    parser.add_argument('--corpus', choices=['wider', 'coco', 'group-selfie', 'ucf-selfies'], default='wider')
    parser.add_argument('--photos', type=Path, help='Compare proposals on a local JPEG folder (unlabeled)')
    parser.add_argument('--predictions', type=Path, help='Save proposals for review, or mismatches on labeled sets')
    parser.add_argument('--tiles', action='store_true', help='Also score an overlapping-tile search on every photo')
    parser.add_argument('--portrait-scale', action='store_true', help='Include the half-scale full-image portrait pass')
    parser.add_argument('--confirmed-fallback', action='store_true', help='Include additional mesh-confirmed BlazeFace boxes')
    args = parser.parse_args()
    models = Models(Path('app/src/main/assets'))
    def full_photo(image):
        hits = models.new(image)
        if args.portrait_scale:
            hits = models.portrait_scale(image, hits)
        return models.supplement(image, hits, models.old(image)) if args.confirmed_fallback else hits
    data = args.data
    if args.corpus == 'ucf-selfies':
        limit = args.limit or 2048
        rows = []
        with tarfile.open(data/'ucf-selfies.tar.gz', 'r|gz') as archive:
            for entry in archive:
                if not entry.isfile() or not entry.name.lower().endswith(('.jpg', '.jpeg')) or Path(entry.name).name.startswith('.'):
                    continue
                with Image.open(io.BytesIO(archive.extractfile(entry).read())) as raw:
                    image = ImageOps.exif_transpose(raw).convert('RGB')
                old, new = models.old(image), models.new(image)
                portrait = models.portrait_scale(image, new)
                row = dict(file=entry.name, old=len(old), new=len(new), portrait=len(portrait))
                if args.confirmed_fallback:
                    row['combined'] = len(models.supplement(image, portrait, old))
                rows.append(row)
                if len(rows) == limit:
                    break
        for key in ['old', 'new', 'portrait'] + (['combined'] if args.confirmed_fallback else []):
            print(key, 'selfies with at least one proposal', sum(row[key] > 0 for row in rows), 'of', len(rows))
        if args.predictions:
            args.predictions.write_text(json.dumps(rows), encoding='utf-8')
        return
    if args.photos:
        paths = sorted(p for p in args.photos.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg'))
        rows = []
        for path in paths[args.start:][:args.limit]:
            with Image.open(path) as source:
                source.draft('RGB', (1024, 1024))
                image = ImageOps.exif_transpose(source).convert('RGB')
            norm = np.array(list(image.size) * 2)
            baseline = models.old(image)
            full = full_photo(image)
            row = dict(file=str(path.relative_to(args.photos)),
                       old=[(b / norm).tolist() for b in baseline],
                       new=[(b / norm).tolist() for b in full])
            if args.tiles:
                row['tiles'] = [(b / norm).tolist() for b in zoomed(models, image, full)]
            rows.append(row)
        for detector in (('old', 'new', 'tiles') if args.tiles else ('old', 'new')):
            print(detector, 'proposals', sum(len(r[detector]) for r in rows),
                  'photos with hits', sum(bool(r[detector]) for r in rows), 'of', len(rows))
        if args.predictions:
            args.predictions.write_text(json.dumps(rows), encoding='utf-8')
        return
    if args.corpus == 'wider':
        records = [('WIDER_val/images/'+name, truth, ignored) for name, truth, ignored in annotations(data)]
        archive_name = 'WIDER_val.zip'
    elif args.corpus == 'group-selfie':
        archive_name = 'selfiebench.zip'
        with zipfile.ZipFile(data/archive_name) as archive:
            name = next(n for n in archive.namelist() if n.endswith('/SelfieImg/selfie.jpg'))
            with Image.open(archive.open(name)) as source:
                scale = np.array(list(source.size) * 2)
            gt = next(n for n in archive.namelist() if n.endswith('/gt_bbx/selfie.txt'))
            normalized = np.loadtxt(archive.open(gt))[:, 1:]
            center, half = normalized[:, :2], normalized[:, 2:] / 2
            boxes = np.column_stack((center-half, center+half)) * scale
        records = [(name, boxes, np.empty((0,4)))]
    else:
        with zipfile.ZipFile(data / 'coco-instances.zip') as archive:
            coco = json.loads(archive.read('annotations/instances_val2017.json'))
        people = {a['image_id'] for a in coco['annotations'] if a['category_id'] == 1}
        empty = np.empty((0, 4))
        records = [('val2017/'+i['file_name'], empty, empty) for i in coco['images'] if i['id'] not in people]
        archive_name = 'coco-val.zip'
    records = records[args.start:][:args.limit]
    updated = 'YuNet + verified BlazeFace' if args.confirmed_fallback else 'YuNet'
    labels = ['BlazeFace', updated] + ([updated + ' with tiles'] if args.tiles else [])
    totals = np.zeros((len(labels), 9), dtype=int)
    perfect = np.zeros(len(labels), dtype=int)
    elapsed = np.zeros(len(labels))
    errors = []
    with zipfile.ZipFile(data / archive_name) as archive:
        for index, (name, truth, ignored) in enumerate(records, 1):
            with Image.open(io.BytesIO(archive.read(name))) as source:
                image = source.convert('RGB')
            for j, detect in enumerate((models.old, full_photo)):
                start = time.perf_counter()
                predicted = detect(image)
                elapsed[j] += time.perf_counter()-start
                counts = measure(predicted, truth, ignored)
                totals[j] += counts
                perfect[j] += int(counts[1] + counts[2] == 0)
            if args.tiles:
                # The last prediction list is YuNet's full-frame result.
                start = time.perf_counter()
                predicted = zoomed(models, image, predicted)
                counts = measure(predicted, truth, ignored)
                elapsed[2] += time.perf_counter()-start
                totals[2] += counts
                perfect[2] += int(counts[1] + counts[2] == 0)
            if args.predictions and counts[1] + counts[2]:
                errors.append(dict(file=name, size=image.size,
                                   predicted=[b.tolist() for b in predicted], truth=truth.tolist(),
                                   ignored=ignored.tolist(), counts=counts[:3].tolist()))
            if index % 500 == 0:
                print(f'{index}/{len(records)}', flush=True)
    print('TP FP FN | TP by height <32, 32-95, >=96 | truth by height | ms/image')
    if args.tiles:
        elapsed[2] += elapsed[1]
    for j, label in enumerate(labels):
        print(label, totals[j].tolist(), round(elapsed[j]*1000/len(records), 1), 'exact images', perfect[j])
    print('Images', len(records))
    if args.predictions:
        args.predictions.write_text(json.dumps(errors), encoding='utf-8')


if __name__ == '__main__':
    main()
