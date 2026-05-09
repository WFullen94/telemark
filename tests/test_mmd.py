"""Tests for MMD test."""
import numpy as np
import pytest
from telemark.mmd import mmd_test, MMDResult


def test_mmd_separable_distributions():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (50, 4))
    Y = rng.normal(3, 1, (50, 4))
    result = mmd_test(X, Y, n_permutations=100)
    assert result.significant
    assert result.mmd_squared > 0


def test_mmd_identical_distributions():
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, (50, 4))
    Y = rng.normal(0, 1, (50, 4))
    result = mmd_test(X, Y, n_permutations=100, seed=42)
    assert isinstance(result, MMDResult)
    assert result.p_value >= 0.0


def test_mmd_result_str():
    result = MMDResult(mmd_squared=0.123, p_value=0.01, significant=True)
    s = str(result)
    assert "0.1230" in s
    assert "SIGNIFICANT" in s


def test_mmd_dataset_method():
    from telemark.dataset import SignalDataset
    ds = SignalDataset(signal_type="password")
    for i in range(30):
        ds.add(f"password{i}", source="human")
    for i in range(30):
        ds.add(f"xK9@mP{i}!zA", source="llm")
    result = ds.mmd_test(n_permutations=50)
    assert isinstance(result, MMDResult)


def test_mmd_empty_raises():
    from telemark.dataset import SignalDataset
    ds = SignalDataset(signal_type="password")
    ds.add("hello", source="human")
    with pytest.raises(ValueError):
        ds.mmd_test()
