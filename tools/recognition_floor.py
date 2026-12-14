"""Audit the maximum recall possible when selecting fixed SCRFD proposals."""
import csv
import io
import random
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from benchmark_face_detection import annotations, measure, overlap
from benchmark_group_detail import detector, passes, suppress_overlaps


def maximum(edges):
    owner = {}

    def add(face, seen):
        for box in edges[face]:
            if box in seen:
                continue
            seen.add(box)
            if box not in owner or add(owner[box], seen):
                owner[box] = face
                return True
        return False

    return sum(add(i, set()) for i in range(len(edges)))


def main():
    folder = Path('build')
    records = [r for r in annotations(folder) if ('--Group/' in r[0] or '--Family_Group/' in r[0])
               and 3 <= len(r[1]) <= 24]
    random.Random(92577).shuffle(records)
    models = [detector(Path('app/src/main/flagship_assets/face_detection_scrfd_10g.onnx'),
                       size, min_score=-np.inf, suppress=False) for size in (640, 960, 1280)]
    with zipfile.ZipFile(folder/'WIDER_val.zip') as archive, open(folder/'group-floor.csv','w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['image','index','width','height','current_iou','raw_two_iou','raw_three_iou','best_score_at_half_iou'])
        total = np.zeros(9, dtype=int)
        for n,(name, truth, ignored) in enumerate(records[50:150],1):
            image = Image.open(io.BytesIO(archive.read('WIDER_val/images/'+name))).convert('RGB')
            raw = [model(image) for model in models]
            scores, boxes = [np.concatenate(part) for part in zip(*raw)]
            cut = len(raw[0][0])+len(raw[1][0])
            def standard(i):
                s,b = raw[i]
                return lambda _: suppress_overlaps(zip(s[s>=.50],b[s>=.50]))
            current = passes(image, standard(0), standard(1))[-1]
            extra = [(s,b) for s,b in zip(scores,boxes) if s>=.50]
            combined = suppress_overlaps(extra)
            sets = [current, [b for _,b in combined]]
            edges = [[],[],[]]
            for i,t in enumerate(truth):
                base = overlap(t,np.asarray(current).reshape(-1,4))
                all_iou = overlap(t,boxes)
                for graph,values in zip(edges,(base,all_iou[:cut],all_iou)):
                    graph.append(np.flatnonzero(values>=.50))
                writer.writerow([name,i,*list(t[2:]-t[:2]),base.max(initial=0),all_iou[:cut].max(),
                                 all_iou.max(),scores[all_iou>=.5].max(initial=0)])
            total += [len(truth), *[maximum(e) for e in edges],
                      *measure(sets[0],truth,ignored)[:2],*measure(sets[1],truth,ignored)[:2],len(boxes)]
            if n%10==0:
                stream.flush()
                print(n, 'truth, ceilings (current, raw two, raw three), current TP FP, three TP FP, boxes', total,flush=True)


if __name__ == '__main__':
    main()
