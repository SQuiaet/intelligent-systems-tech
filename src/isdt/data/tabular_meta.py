from __future__ import annotations

import numpy as np
import pandas as pd


def extract_tabular_metadata(x_flat: np.ndarray) -> pd.DataFrame:
    """Извлекает второй тип данных — табличные метаданные из плоских изображений (N, 3072)."""
    imgs = x_flat.reshape(-1, 3, 32, 32)
    r = imgs[:, 0, :, :]
    g = imgs[:, 1, :, :]
    b = imgs[:, 2, :, :]

    r_mean = r.mean(axis=(1, 2))
    g_mean = g.mean(axis=(1, 2))
    b_mean = b.mean(axis=(1, 2))

    r_std = r.std(axis=(1, 2))
    g_std = g.std(axis=(1, 2))
    b_std = b.std(axis=(1, 2))

    brightness = (r_mean + g_mean + b_mean) / 3.0
    contrast = imgs.std(axis=(1, 2, 3))
    max_rgb = np.maximum(np.maximum(r_mean, g_mean), b_mean)
    min_rgb = np.minimum(np.minimum(r_mean, g_mean), b_mean)
    saturation = max_rgb - min_rgb

    return pd.DataFrame(
        {
            "r_mean": r_mean,
            "g_mean": g_mean,
            "b_mean": b_mean,
            "r_std": r_std,
            "g_std": g_std,
            "b_std": b_std,
            "brightness": brightness,
            "contrast": contrast,
            "saturation": saturation,
            "spatial_grad": np.abs(np.diff(imgs, axis=3)).mean(axis=(1, 2, 3)),
        }
    )
