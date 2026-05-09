"""Tests for Phase 2 fusion classifier."""
import numpy as np
import pytest
from telemark.dataset import SignalDataset
from telemark.fusion import FusionClassifier, train_and_evaluate, _auc_roc, _normalize


def _make_separable_dataset(signal_type="password", n=100) -> SignalDataset:
    """Human: short lowercase. LLM: mixed case + numbers + symbols → clearly separable."""
    ds = SignalDataset(signal_type=signal_type)
    rng = np.random.default_rng(42)
    for i in range(n):
        ds.add(f"password{i}", source="human")
    for i in range(n):
        ds.add(f"xK9@mP{i}!zA#", source="llm", provider="openai", model="gpt-4o-mini")
    return ds


def _make_identical_dataset(n=100) -> SignalDataset:
    ds = SignalDataset(signal_type="password")
    for i in range(n):
        ds.add(f"password{i}", source="human")
        ds.add(f"password{i}", source="llm")
    return ds


# --- FusionClassifier unit tests ---

def test_classifier_fits_and_predicts():
    X = np.array([[0.1, 0.2], [0.9, 0.8], [0.15, 0.25], [0.85, 0.75]])
    y = np.array([0, 1, 0, 1])
    clf = FusionClassifier()
    clf.fit(X, y)
    proba = clf.predict_proba(X)
    assert proba.shape == (4,)
    assert all(0.0 <= p <= 1.0 for p in proba)


def test_classifier_separable_data_high_auc():
    n = 50
    X = np.vstack([np.random.default_rng(0).normal(0, 0.5, (n, 4)),
                   np.random.default_rng(1).normal(3, 0.5, (n, 4))])
    y = np.array([0]*n + [1]*n)
    clf = FusionClassifier()
    clf.fit(X, y)
    scores = clf.predict_proba(X)
    auc = _auc_roc(y, scores)
    assert auc > 0.9


def test_classifier_identical_distributions():
    n = 50
    X = np.random.default_rng(42).normal(0, 1, (n*2, 4))
    y = np.array([0]*n + [1]*n)
    clf = FusionClassifier()
    clf.fit(X, y)
    scores = clf.predict_proba(X)
    auc = _auc_roc(y, scores)
    # Can't do better than chance
    assert auc < 0.75


# --- _auc_roc ---

def test_auc_perfect_separation():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert _auc_roc(y, scores) == pytest.approx(1.0)


def test_auc_random_chance():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 50)
    scores = rng.uniform(0, 1, 100)
    auc = _auc_roc(y, scores)
    assert 0.3 < auc < 0.7


def test_auc_all_same_label_returns_half():
    y = np.array([1, 1, 1, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    assert _auc_roc(y, scores) == pytest.approx(0.5)


# --- train_and_evaluate ---

def test_train_evaluate_returns_fusion_result():
    from telemark.fusion import FusionResult
    ds = _make_separable_dataset(n=60)
    result = train_and_evaluate(ds)
    assert isinstance(result, FusionResult)


def test_train_evaluate_separable_data_high_auc():
    ds = _make_separable_dataset(n=100)
    result = train_and_evaluate(ds)
    assert result.auc > 0.7


def test_train_evaluate_identical_data_low_auc():
    ds = _make_identical_dataset(n=100)
    result = train_and_evaluate(ds)
    assert result.auc < 0.75


def test_train_evaluate_counts():
    ds = _make_separable_dataset(n=100)
    result = train_and_evaluate(ds)
    assert result.n_train + result.n_test == 200


def test_feature_weights_all_present():
    from telemark.features import FEATURE_NAMES
    ds = _make_separable_dataset(n=80)
    result = train_and_evaluate(ds)
    assert set(result.feature_weights.keys()) == set(FEATURE_NAMES)


def test_report_runs():
    ds = _make_separable_dataset(n=60)
    result = train_and_evaluate(ds)
    report = result.report()
    assert "AUC" in report
    assert "accuracy" in report.lower() or "Accuracy" in report


def test_cross_signal_evaluation():
    from telemark.fusion import CrossSignalResult
    ds_train = _make_separable_dataset(signal_type="password", n=100)
    ds_test = _make_separable_dataset(signal_type="log_line", n=60)
    result = train_and_evaluate(ds_train, test_on=[ds_test])
    assert len(result.cross_signal_results) == 1
    csr = result.cross_signal_results[0]
    assert isinstance(csr, CrossSignalResult)
    assert csr.signal_type_train == "password"
    assert csr.signal_type_test == "log_line"
    assert 0.0 <= csr.auc <= 1.0
