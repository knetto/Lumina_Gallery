"""Export pre-L2 FP16 AdaFace IR101 ONNX model and verify parity against FP32."""
import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxconverter_common import float16

INPUT_PATH = Path("build/eval/models/adaface_ir_101.onnx")
OUTPUT_PATH = Path("build/eval/models/adaface_ir_101_fp16.onnx")
EXPECTED_INPUT_SHA256 = "f2eb07d03de0af560a82e1214df799fec5e09375d43521e2868f9dc387e5a43e"
CACHE_PATH = Path("build/eval/cache/lfw_aligned_112.npz")


def sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def preprocess_bgr(images_rgb: np.ndarray) -> np.ndarray:
    bgr = images_rgb[:, :, :, ::-1].astype(np.float32)
    return np.ascontiguousarray(((bgr - 127.5) / 127.5).transpose(0, 3, 1, 2), dtype=np.float32)


def main() -> None:
    actual_in_sha = sha256_hex(INPUT_PATH)
    assert actual_in_sha == EXPECTED_INPUT_SHA256, (
        f"Unexpected input SHA-256: {actual_in_sha} != {EXPECTED_INPUT_SHA256}"
    )

    model = onnx.load(str(INPUT_PATH))
    nodes = model.graph.node
    assert nodes[-1].op_type == "Div" and nodes[-2].op_type == "ReduceL2", (
        f"Unexpected trailing nodes: {[n.op_type for n in nodes[-4:]]}"
    )
    assert len(model.graph.output) == 1 and model.graph.output[0].name == "output"

    del nodes[-2:]
    assert nodes[-1].op_type == "BatchNormalization", f"Expected BatchNormalization, got {nodes[-1].op_type}"
    nodes[-1].output[0] = "output"

    raw_fp32_bytes = model.SerializeToString()

    model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model_fp16, str(OUTPUT_PATH), save_as_external_data=False)

    size_bytes = OUTPUT_PATH.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    assert size_mb < 135.0, f"FP16 model too large: {size_mb:.2f} MB"

    with np.load(CACHE_PATH, allow_pickle=False) as data:
        crops = data["crops"][:40]

    rng = np.random.RandomState(42)
    noise = rng.randint(60, 190, size=(20, 112, 112, 3), dtype=np.uint8)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3

    sess_fp32 = ort.InferenceSession(raw_fp32_bytes, opts, providers=["CPUExecutionProvider"])
    sess_fp16 = ort.InferenceSession(str(OUTPUT_PATH), opts, providers=["CPUExecutionProvider"])

    in_name_32 = sess_fp32.get_inputs()[0].name
    in_name_16 = sess_fp16.get_inputs()[0].name
    assert in_name_16 == in_name_32

    x_clean = preprocess_bgr(crops)
    x_noise = preprocess_bgr(noise)

    out_32 = sess_fp32.run(None, {in_name_32: x_clean})[0]
    out_16 = sess_fp16.run(None, {in_name_16: x_clean})[0]
    noise_16 = sess_fp16.run(None, {in_name_16: x_noise})[0]

    norms_32 = np.linalg.norm(out_32, axis=1)
    norms_16 = np.linalg.norm(out_16, axis=1)
    noise_norms_16 = np.linalg.norm(noise_16, axis=1)

    cos = np.sum((out_32 / norms_32[:, None]) * (out_16 / norms_16[:, None]), axis=1)
    min_cos = float(cos.min())
    med_cos = float(np.median(cos))
    max_norm_diff = float(np.abs(norms_32 - norms_16).max())
    clean_med_norm = float(np.median(norms_16))
    noise_max_norm = float(noise_norms_16.max())

    print(
        f"size_mb={size_mb:.2f} min_cos={min_cos:.6f} med_cos={med_cos:.6f} "
        f"max_norm_diff={max_norm_diff:.4f} clean_med_norm={clean_med_norm:.2f} "
        f"noise_max_norm={noise_max_norm:.2f}"
    )

    assert min_cos >= 0.9999, f"min_cos too low: {min_cos}"
    assert max_norm_diff <= 0.05, f"max_norm_diff too high: {max_norm_diff}"
    assert 20.0 <= clean_med_norm <= 26.0, f"clean_med_norm out of range: {clean_med_norm}"
    assert noise_max_norm < 14.5, f"noise_max_norm too high: {noise_max_norm}"

    out_sha = sha256_hex(OUTPUT_PATH)
    print(f"SHA256={out_sha}")


if __name__ == "__main__":
    main()
