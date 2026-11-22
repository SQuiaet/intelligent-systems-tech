from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.preprocessing import StandardScaler

from isdt.configs.lab2 import Lab2Config


def test_negative_configs_rejected() -> None:
    with pytest.raises(ValidationError):
        Lab2Config(raw_data_dir="data/missing_dir")
    with pytest.raises(ValidationError):
        Lab2Config(noise_rate=0.95)
    with pytest.raises(ValidationError):
        Lab2Config(chunk_size=16, n_components=50)


def test_data_leakage_trap() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(200, 16))
    x_test_shifted = rng.normal(loc=5.0, scale=2.0, size=(100, 16))

    scaler_clean = StandardScaler().fit(x_train)
    scaler_leaked = StandardScaler().fit(np.vstack([x_train, x_test_shifted]))

    assert not np.allclose(scaler_clean.mean_, scaler_leaked.mean_, atol=1e-2)
    assert np.allclose(scaler_clean.mean_, x_train.mean(axis=0), atol=1e-6)
