from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from isdt.configs.lab5 import Lab5Config
from isdt.data.cifar10 import inject_label_noise
from isdt.data.tabular_meta import extract_tabular_metadata


class SyntheticDataGenerator:
    """Управляемый генератор синтетических данных (профиль P2: изображения + таблица)."""

    def __init__(self, cfg: Lab5Config) -> None:
        self.cfg = cfg

    def generate(
        self, x_real: np.ndarray | None = None, y_real: np.ndarray | None = None
    ) -> tuple[np.ndarray, pd.DataFrame]:
        rng = np.random.default_rng(self.cfg.seed)
        n = self.cfg.n_samples
        drift = self.cfg.drift

        if self.cfg.mode == "similar":
            if x_real is None or y_real is None:
                raise ValueError(
                    "Для режима 'similar' требуются реальные данные (x_real, y_real)"
                )

            # Веса классов с учётом ручки перекоса долей (class_shift_factor)
            class_weights = np.ones(10, dtype=np.float64)
            if drift.class_shift_factor > 0.0:
                # Усиливаем первые 3 класса и ослабляем остальные
                class_weights[:3] += drift.class_shift_factor * 3.0
                class_weights[3:] = np.maximum(0.1, 1.0 - drift.class_shift_factor)
            class_probs = class_weights / class_weights.sum()

            chosen_classes = rng.choice(10, size=n, p=class_probs)
            indices = np.empty(n, dtype=np.int64)
            for c in range(10):
                c_mask = np.flatnonzero(y_real == c)
                c_need = int((chosen_classes == c).sum())
                if c_need > 0:
                    indices[chosen_classes == c] = rng.choice(
                        c_mask, size=c_need, replace=True
                    )

            x_syn = x_real[indices].copy().astype(np.float32)
            y_syn = y_real[indices].copy().astype(np.int32)

            # Микро-аугментации (горизонтальный флип + слабый гауссовский шум)
            imgs = x_syn.reshape(-1, 3, 32, 32)
            flip_mask = rng.random(n) < 0.5
            imgs[flip_mask] = imgs[flip_mask, :, :, ::-1]
            noise = rng.normal(loc=0.0, scale=0.015, size=imgs.shape).astype(np.float32)
            x_syn = np.clip((imgs + noise).reshape(n, 3072), 0.0, 1.0)
        else:
            # Режим 'random': случайный шум в допустимых пределах [0, 1]
            x_syn = rng.uniform(0.0, 1.0, size=(n, 3072)).astype(np.float32)
            class_probs = np.ones(10, dtype=np.float64) / 10.0
            if drift.class_shift_factor > 0.0:
                class_probs[:3] += drift.class_shift_factor
                class_probs /= class_probs.sum()
            y_syn = rng.choice(10, size=n, p=class_probs).astype(np.int32)

        # Применение ручки сдвига средних (mean_shift) и сезонности (seasonality_amp)
        if drift.mean_shift != 0.0:
            x_syn = np.clip(x_syn + drift.mean_shift, 0.0, 1.0)

        if drift.seasonality_amp > 0.0:
            t = np.linspace(0.0, 4.0 * np.pi, n, dtype=np.float32)[:, None]
            seasonal_wave = (drift.seasonality_amp * np.sin(t)).astype(np.float32)
            x_syn = np.clip(x_syn + seasonal_wave, 0.0, 1.0)

        # Применение ручки переворота меток (label_flip_rate — проблема варианта 15)
        if drift.label_flip_rate > 0.0:
            y_syn = inject_label_noise(
                y_syn, noise_rate=drift.label_flip_rate, seed=self.cfg.seed
            )

        df_syn = extract_tabular_metadata(x_syn)
        df_syn.insert(0, "sample_id", np.arange(n, dtype=np.int64))
        df_syn["label"] = y_syn
        return x_syn, df_syn


def compute_sample_hash(x_syn: np.ndarray, df_syn: pd.DataFrame) -> str:
    """Считает побайтовый SHA-256 хеш сгенерированной выборки и таблицы."""
    sha = hashlib.sha256()
    sha.update(np.ascontiguousarray(x_syn).tobytes())
    sha.update(df_syn.to_csv(index=False).encode("utf-8"))
    return sha.hexdigest()
