"""Compare SCRFD group proposals before Android verification. Run from the repository root."""
import io
import random
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from benchmark_face_detection import annotations, letterbox, measure, overlap


def detector(path, size, min_score=.50, suppress=True):
    options = ort.SessionOptions()
    options.log_severity_level = 3  # SCRFD exports static output hints even for dynamic inputs.
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])

    def detect(image):
        frame, offset, scale = letterbox(image, size)
        tensor = ((frame.astype('float32') - 127.5) / 128).transpose(2, 0, 1)[None]
        outputs = session.run(None, {session.get_inputs()[0].name: tensor})
        hits = []
        for i, stride in enumerate((8, 16, 32)):
            scores = outputs[i].ravel()
            idx = np.flatnonzero(scores >= min_score)
            y, x = divmod(idx // 2, size // stride)
            distances = outputs[i+3][idx] * [-1, -1, 1, 1]
            boxes = ((distances + np.column_stack((x, y, x, y))) * stride - offset) * scale
            hits.append((scores[idx], np.clip(boxes, 0, list(image.size)*2)))
        scores, boxes = (np.concatenate(part) for part in zip(*hits))
        if not suppress:
            return scores, boxes
        return suppress_overlaps(zip(scores, boxes))
    return detect


def suppress_overlaps(hits):
    kept = []
    for score, box in sorted(hits, key=lambda hit: -hit[0]):
        if not kept or max(overlap(box, np.array([b for _, b in kept]))) < .40:
            kept.append((score, box))
    return kept


def near_group(box, primary, size, both=False):
    w, h = size
    x, y = (box[:2] + box[2:]) / 2
    height = box[3] - box[1]
    centers = [(p[0]+p[2])/2 for score, p in primary
               if score >= .62 and .55 * height <= p[3]-p[1] <= 1.85 * height
               and abs((p[0]+p[2])/2-x) <= .25*w and abs((p[1]+p[3])/2-y) <= .15*h]
    return len(centers) >= 2 and (not both or min(centers) < x < max(centers))


def passes(image, standard, detail):
    primary = standard(image)
    candidates = [(score,b) for score, b in detail(image) if score >= .50 and
             b[2]-b[0] < image.width*.12 and
             (not primary or max(overlap(b, np.array([p for _, p in primary]))) < .30)]
    extra = [b for score,b in candidates if score >= .62]
    boxes = [b for _, b in primary]
    guarded = [b for b in extra if near_group(b, primary, image.size)]
    interior = [b for score,b in candidates if score < .62 and near_group(b, primary, image.size, both=True)]
    return boxes, boxes + extra, boxes + guarded, boxes + guarded + interior


def main():
    from score_group_roles import SCENES, read_run, score
    folder = Path('build')
    models = Path('app/src/main')
    standard = detector(models/'flagship_assets/face_detection_scrfd_10g.onnx', 640)
    detail = detector(models/'flagship_assets/face_detection_scrfd_10g.onnx', 960)
    records = [r for r in annotations(folder) if ('--Group/' in r[0] or '--Family_Group/' in r[0])
               and 3 <= len(r[1]) <= 24]
    random.Random(92577).shuffle(records)
    print('group images', len(records), flush=True)
    with zipfile.ZipFile(folder/'WIDER_val.zip') as archive:
        run = next(folder.glob('android-recognition-groups*healingfinal.jsonl'), None)
        if run:
            roles = np.zeros((4, 7), dtype=int)
            rows = read_run(run)
            for idx, (_, wanted, unwanted) in SCENES.items():
                ref, _ = rows[f'groups-{idx:04}.jpg']
                image = Image.open(io.BytesIO(archive.read('WIDER_val/images/'+ref['source']))).convert('RGB')
                for j, boxes in enumerate(passes(image, standard, detail)):
                    subjects = [dict(pet=False, box=b/(image.size*2)) for b in boxes]
                    roles[j] += score(ref, dict(subjects=subjects), wanted, unwanted)
            print('role proposals (total wanted, found, linked, total unwanted, found, linked, unmatched)', roles, flush=True)
        for split, rows in [('development', records[:50]), ('validation', records[50:150])]:
            totals = np.zeros((4, 9), dtype=int)
            for name, truth, ignored in rows:
                image = Image.open(io.BytesIO(archive.read('WIDER_val/images/'+name))).convert('RGB')
                for i, predictions in enumerate(passes(image, standard, detail)):
                    totals[i] += measure(predictions, truth, ignored)
            print(split, len(rows), 'TP FP FN, matched by height, total by height', totals, flush=True)


if __name__ == '__main__':
    main()

