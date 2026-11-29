from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from isdt.configs.lab5 import DriftKnobs, Lab5Config
from isdt.data.synthetic_generator import SyntheticDataGenerator, compute_sample_hash
from isdt.utils.drift import compute_ks, compute_psi


@pytest.fixture
def dummy_real_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    x = np.clip(rng.normal(loc=0.48, scale=0.22, size=(500, 3072)), 0.0, 1.0).astype(
        np.float32
    )
    y = np.tile(np.arange(10, dtype=np.int32), 50)
    return x, y


def test_bad_configs_rejected() -> None:
    """Негативный контроль: плохие конфигурации отклоняются схемой pydantic."""
    with pytest.raises(ValidationError):
        Lab5Config(raw_data_dir="data/no_such_dir")
    with pytest.raises(ValidationError):
        Lab5Config(mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Lab5Config(drift=DriftKnobs(label_flip_rate=0.95))


def test_reproducibility_by_seed(
    dummy_real_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Два прогона с одинаковым seed дают побайтово идентичный хеш, с разным — отличный."""
    x_real, y_real = dummy_real_data
    cfg1 = Lab5Config(mode="similar", n_samples=200, seed=42)
    cfg2 = Lab5Config(mode="similar", n_samples=200, seed=42)
    cfg3 = Lab5Config(mode="similar", n_samples=200, seed=99)

    h1 = compute_sample_hash(*SyntheticDataGenerator(cfg1).generate(x_real, y_real))
    h2 = compute_sample_hash(*SyntheticDataGenerator(cfg2).generate(x_real, y_real))
    h3 = compute_sample_hash(*SyntheticDataGenerator(cfg3).generate(x_real, y_real))

    assert h1 == h2
    assert h1 != h3


def test_modes_difference_and_schema(
    dummy_real_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Проверка схемы выхода, диапазонов [0, 1] и отличия режимов similar vs random."""
    x_real, y_real = dummy_real_data
    x_sim, df_sim = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=300, seed=42)
    ).generate(x_real, y_real)
    _x_rnd, df_rnd = SyntheticDataGenerator(
        Lab5Config(mode="random", n_samples=300, seed=42)
    ).generate()

    assert x_sim.shape == (300, 3072)
    assert x_sim.min() >= 0.0 and x_sim.max() <= 1.0
    assert {"sample_id", "brightness", "contrast", "label"}.issubset(df_sim.columns)

    psi_sim = compute_psi(
        df_sim["brightness"].to_numpy(), df_sim["brightness"].to_numpy()
    )
    psi_rnd = compute_psi(
        df_sim["brightness"].to_numpy(), df_rnd["brightness"].to_numpy()
    )
    assert psi_sim < 0.05
    assert psi_rnd > 0.20


def test_all_four_drift_knobs(dummy_real_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Каждая из 4 ручек дрейфа фактически изменяет целевое распределение."""
    x_real, y_real = dummy_real_data
    _, df_base = SyntheticDataGenerator(
        Lab5Config(mode="similar", n_samples=400, seed=42)
    ).generate(x_real, y_real)

    # 1. Сдвиг средних (mean_shift)
    _, df_mean = SyntheticDataGenerator(
        Lab5Config(
            mode="similar", n_samples=400, seed=42, drift=DriftKnobs(mean_shift=0.25)
        )
    ).generate(x_real, y_real)
    assert df_mean["brightness"].mean() - df_base["brightness"].mean() > 0.15

    # 2. Изменение долей классов (class_shift_factor)
    _, df_cls = SyntheticDataGenerator(
        Lab5Config(
            mode="similar",
            n_samples=400,
            seed=42,
            drift=DriftKnobs(class_shift_factor=0.7),
        )
    ).generate(x_real, y_real)
    share_top3_base = (df_base["label"] < 3).mean()
    share_top3_drift = (df_cls["label"] < 3).mean()
    assert share_top3_drift - share_top3_base > 0.25

    # 3. Переворот меток (label_flip_rate)
    _, df_flip = SyntheticDataGenerator(
        Lab5Config(
            mode="similar",
            n_samples=400,
            seed=42,
            drift=DriftKnobs(label_flip_rate=0.35),
        )
    ).generate(x_real, y_real)
    flip_share = float((df_flip["label"] != df_base["label"]).mean())
    assert 0.25 <= flip_share <= 0.45

    # 4. Сезонность (seasonality_amp)
    _, df_seas = SyntheticDataGenerator(
        Lab5Config(
            mode="similar",
            n_samples=400,
            seed=42,
            drift=DriftKnobs(seasonality_amp=0.25),
        )
    ).generate(x_real, y_real)
    assert (
        compute_ks(df_base["brightness"].to_numpy(), df_seas["brightness"].to_numpy())
        > 0.15
    )
