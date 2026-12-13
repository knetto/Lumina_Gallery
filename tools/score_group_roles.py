"""Compare viewer and People decisions on reviewed WIDER fixtures from seed 261213.

These are reviewer judgments, not official WIDER categories. Exclude ambiguous
positions (e.g. nearly hidden heads). Use the same input hashes on both builds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from benchmark_face_detection import overlap


# Photo index -> (event folder, wanted annotation indices, unwanted indices)
SCENES = {
    1: ('17--Ceremony', [4, 5, 6], [0, 1, 2, 3]),  # officiant and couple
    5: ('3--Riot', [0, 1], [2, 3, 6]),  # spectators on the far left
    7: ('26--Soldier_Drilling', [3, 4, 5, 8], [0, 1, 2, 7]),  # table and nearby guests
    9: ('16--Award_Ceremony', [3, 4], [0, 1, 2, 5, 6, 7, 8, 9, 10]),
    10: ('13--Interview', [], range(4)),  # film poster
    15: ('37--Soccer', range(14), []),  # posed portrait, including rear row
    17: ('0--Parade', [1, 5, 6, 9], [16, 17]),  # front marchers and distant spectators
    18: ('12--Group', [0, 1], []),  # both players
    19: ('16--Award_Ceremony', range(7), []),  # panel and presenter
}


def read_run(path):
    rows = {r['file']: r for r in map(json.loads, path.read_text(encoding='utf8').splitlines())}
    scores = json.loads(path.with_name(path.stem + '-score.json').read_text(encoding='utf8'))
    return {entry['file']: (entry, rows[entry['file']]) for entry in scores}


def score(entry, row, wanted, unwanted):
    targets = np.asarray(entry['target_boxes'])
    hits = [face for face in row['subjects'] if not face['pet']]
    pairs = sorted(((value, i, j) for i, face in enumerate(hits)
                    for j, value in enumerate(overlap(np.array(face['box']) * (entry['size'] * 2), targets))
                    if value >= .50), reverse=True)
    used, visible, linked = set(), set(), set()
    for _, i, j in pairs:
        if i not in used and j not in visible:
            used.add(i)
            visible.add(j)
            if hits[i].get('personId'):
                linked.add(j)
    return np.array([len(wanted), len(visible.intersection(wanted)), len(linked.intersection(wanted)),
                     len(unwanted), len(visible.intersection(unwanted)), len(linked.intersection(unwanted)),
                     len(hits) - len(used)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    hashes = {}
    for path in args.runs:
        run = read_run(path)
        total = np.zeros(7, dtype=int)
        print(path.name, 'wanted visible linked | unwanted visible linked | unmatched')
        for index, (folder, wanted, unwanted) in SCENES.items():
            name = f'groups-{index:04}.jpg'
            entry, row = run[name]
            if (not entry['source'].startswith(folder + '/') or
                    hashes.setdefault(name, entry['image_sha256']) != entry['image_sha256']):
                raise ValueError(f'Wrong scene or mismatched bytes for {name}')
            counts = score(entry, row, wanted, unwanted)
            total += counts
            print(name, *counts)
        print('Total', *total)


if __name__ == '__main__':
    main()
