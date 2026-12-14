"""Fit the dog visual metric from benchmark_pet_views.py --export build/dev.f32."""
from pathlib import Path

import numpy as np


def main():
    x = np.fromfile('build/dev.f32', dtype='<f4').reshape(200, 4, 384).astype(np.float64)
    if not np.allclose(np.linalg.norm(x, axis=2), 1, atol=1e-5):
        raise ValueError('Expected normalized DINOv2 Small features')
    residuals = (x - x.mean(axis=1, keepdims=True)).reshape(-1, 384)
    values, vectors = np.linalg.eigh(residuals.T @ residuals)
    # Subtract the most variable directions from the dot product, with ridge regularization.
    directions = vectors[:, -64:].T * np.sqrt(values[-64:, None] / (values[-64:, None] + .25))
    path = Path('app/src/main/resources/lumina/dog_metric_v1.bin')
    path.parent.mkdir(parents=True, exist_ok=True)
    directions.astype('<f4').tofile(path)


if __name__ == '__main__':
    main()
