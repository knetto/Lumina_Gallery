"""Cache sparse SCRFD predictions for ScrfdReplay.java. Run from the project root.

Uses WIDER_val.zip and wider_face_split.zip under build/ and the dependencies
from benchmark_face_detection.py. No images or annotations are sent off-device.
"""
import argparse
import io
import random
import struct
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from benchmark_face_detection import annotations, letterbox


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261221)
    args = parser.parse_args()
    data = Path("build")
    rows = list(annotations(data))
    random.Random(args.seed).shuffle(rows)
    assert 0 < args.count <= len(rows)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.log_severity_level = 3  # Export declares 640px output shapes even at 960px.
    session = ort.InferenceSession("app/src/main/flagship_assets/face_detection_scrfd_10g.onnx",
                                   options, providers=["CPUExecutionProvider"])
    with zipfile.ZipFile(data / "WIDER_val.zip") as photos, args.output.open("wb") as out:
        out.write(struct.pack(">ii", 1, args.count))
        for i, (name, truth, ignored) in enumerate(rows[:args.count]):
            with Image.open(io.BytesIO(photos.read("WIDER_val/images/" + name))) as source:
                image = source.convert("RGB")
            out.write(struct.pack(">iiii", *image.size, len(truth), len(ignored)))
            for boxes in (truth, ignored):
                out.write(boxes.astype(">i4").tobytes())
            for size in (640, 960):
                frame, offset, scale = letterbox(image, size)
                w, h = np.rint(np.array(image.size) / scale[:2]).astype(int)
                out.write(struct.pack(">iiii", *offset[:2], w, h))
                rgb = (frame.astype(np.float32) - 127.5) / 128.
                outputs = session.run(None, {session.get_inputs()[0].name: rgb.transpose(2, 0, 1)[None]})
                by_shape = {arr.shape: arr for arr in outputs}
                for stride in (8, 16, 32):
                    count = 2 * (size // stride) ** 2
                    scores = by_shape[count, 1][:, 0]
                    ids = np.flatnonzero(scores >= .50)
                    out.write(struct.pack(">i", len(ids)))
                    out.write(ids.astype(">i4").tobytes())
                    for cols in (1, 4, 10):
                        out.write(by_shape[count, cols][ids].astype(">f4").tobytes())
            if (i + 1) % 50 == 0:
                print(i + 1, flush=True)


if __name__ == "__main__":
    main()
