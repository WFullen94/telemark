"""Tests for SignalDataset and statistical comparison."""
import pytest
import numpy as np
from telemark.dataset import Sample, SignalDataset


def _make_dataset(n_human=20, n_llm=20) -> SignalDataset:
    ds = SignalDataset(signal_type="password")
    # Human: short, simple, low entropy
    for i in range(n_human):
        ds.add(f"password{i}", source="human")
    # LLM: mixed character, higher entropy
    for i in range(n_llm):
        ds.add(f"xK9@mP{i}!zA", source="llm", provider="openai", model="gpt-4o-mini")
    return ds


def test_add_sample():
    ds = SignalDataset(signal_type="password")
    ds.add("hunter2", source="human")
    assert len(ds.samples) == 1
    assert ds.samples[0].source == "human"


def test_add_many():
    ds = SignalDataset(signal_type="log_line")
    ds.add_many(["msg a", "msg b", "msg c"], source="human")
    assert len(ds.samples) == 3


def test_human_samples_filter():
    ds = _make_dataset()
    assert all(s.source == "human" for s in ds.human_samples)


def test_llm_samples_filter():
    ds = _make_dataset()
    assert all(s.source == "llm" for s in ds.llm_samples)


def test_sample_features_extracted():
    ds = SignalDataset(signal_type="password")
    ds.add("hello123", source="human")
    s = ds.samples[0]
    assert s.features.length == 8
    assert s.features.has_number is True


def test_ks_tests_returns_all_features():
    from telemark.features import FEATURE_NAMES
    ds = _make_dataset(n_human=30, n_llm=30)
    ks = ds.ks_tests()
    assert set(ks.keys()) == set(FEATURE_NAMES)


def test_ks_tests_p_values_in_range():
    ds = _make_dataset(n_human=30, n_llm=30)
    for name, (stat, p) in ds.ks_tests().items():
        assert 0.0 <= p <= 1.0, f"{name}: p={p}"
        assert 0.0 <= stat <= 1.0, f"{name}: stat={stat}"


def test_ks_tests_empty_returns_empty():
    ds = SignalDataset(signal_type="password")
    assert ds.ks_tests() == {}


def test_separability_report_runs():
    ds = _make_dataset()
    report = ds.separability_report()
    assert "password" in report
    assert "KS stat" in report


def test_separability_report_no_data():
    ds = SignalDataset(signal_type="password")
    assert ds.separability_report() == "No data."


def test_provider_stored():
    ds = SignalDataset(signal_type="password")
    ds.add("xK9@mP!", source="llm", provider="anthropic", model="claude-haiku")
    assert ds.llm_samples[0].provider == "anthropic"
    assert ds.llm_samples[0].model == "claude-haiku"


def test_identical_distributions_not_significant():
    # Same text for both → KS should NOT be significant for most features
    ds = SignalDataset(signal_type="password")
    texts = [f"password{i}" for i in range(50)]
    ds.add_many(texts, source="human")
    ds.add_many(texts, source="llm")
    ks = ds.ks_tests()
    n_significant = sum(1 for _, p in ks.values() if p < 0.05)
    assert n_significant == 0
