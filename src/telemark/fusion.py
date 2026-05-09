from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from scipy.special import expit  # sigmoid
from scipy.optimize import minimize
from typing import Literal

from .dataset import SignalDataset, Sample
from .features import to_array, FEATURE_NAMES


@dataclass
class FusionResult:
    """Results of training + evaluating the fusion classifier."""
    signal_type: str
    n_train: int
    n_test: int
    auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    feature_weights: dict[str, float]   # feature_name → logistic regression weight
    # Cross-signal results if evaluated on a different dataset
    cross_signal_results: list["CrossSignalResult"] = field(default_factory=list)

    def report(self) -> str:
        lines = [
            f"=== Fusion Classifier: {self.signal_type} ===",
            f"Train: {self.n_train}  Test: {self.n_test}",
            "",
            f"{'Metric':<14} {'Value':>8}",
            "-" * 24,
            f"{'AUC-ROC':<14} {self.auc:>8.4f}",
            f"{'Accuracy':<14} {self.accuracy:>8.4f}",
            f"{'Precision':<14} {self.precision:>8.4f}",
            f"{'Recall':<14} {self.recall:>8.4f}",
            f"{'F1':<14} {self.f1:>8.4f}",
            "",
            "Feature Weights (sorted by |weight|):",
            f"{'Feature':<22} {'Weight':>10}",
            "-" * 34,
        ]
        sorted_weights = sorted(self.feature_weights.items(), key=lambda x: -abs(x[1]))
        for name, w in sorted_weights:
            lines.append(f"{name:<22} {w:>10.4f}")

        if self.cross_signal_results:
            lines.append("")
            lines.append("Cross-Signal Generalization:")
            lines.append(f"{'Train Signal':<18} {'Test Signal':<18} {'AUC':>8} {'Accuracy':>10}")
            lines.append("-" * 58)
            for csr in self.cross_signal_results:
                lines.append(
                    f"{csr.signal_type_train:<18} {csr.signal_type_test:<18} "
                    f"{csr.auc:>8.4f} {csr.accuracy:>10.4f}"
                )

        return "\n".join(lines)


@dataclass
class CrossSignalResult:
    """Result of applying a classifier trained on signal_type_train to signal_type_test."""
    signal_type_train: str
    signal_type_test: str
    auc: float
    accuracy: float


def _normalize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score normalize, return (X_norm, mean, std)."""
    mu = X.mean(axis=0)
    sigma = X.std(axis=0) + 1e-8
    return (X - mu) / sigma, mu, sigma


def _logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.01) -> float:
    """L2-regularized logistic loss."""
    scores = X @ w
    loss = -np.mean(y * np.log(expit(scores) + 1e-10) + (1-y) * np.log(1 - expit(scores) + 1e-10))
    return loss + lam * np.dot(w, w)


def _logistic_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.01) -> np.ndarray:
    scores = X @ w
    residual = expit(scores) - y
    return X.T @ residual / len(y) + 2 * lam * w


def _auc_roc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute AUC-ROC via trapezoidal rule."""
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    tpr_list, fpr_list = [0.0], [0.0]
    tp = fp = 0
    for label in y_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)
    return float(np.trapezoid(tpr_list, fpr_list))


class FusionClassifier:
    """Logistic regression classifier over telemark features."""

    def __init__(self, lam: float = 0.01):
        self.lam = lam
        self.weights: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FusionClassifier":
        X_norm, self.mu, self.sigma = _normalize(X)
        X_bias = np.column_stack([X_norm, np.ones(len(X_norm))])
        w0 = np.zeros(X_bias.shape[1])
        result = minimize(
            _logistic_loss, w0, jac=_logistic_grad,
            args=(X_bias, y, self.lam),
            method="L-BFGS-B",
        )
        self.weights = result.x
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_norm = (X - self.mu) / (self.sigma + 1e-8)
        X_bias = np.column_stack([X_norm, np.ones(len(X_norm))])
        return expit(X_bias @ self.weights)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def _stratified_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        idx = rng.permutation(idx)
        n_test = max(1, int(len(idx) * test_size))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Returns (auc, accuracy, precision, recall, f1)."""
    auc = _auc_roc(y_true, scores)
    accuracy = float(np.mean(y_true == y_pred))
    tp = float(np.sum((y_pred == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return auc, accuracy, precision, recall, f1


def train_and_evaluate(
    dataset: SignalDataset,
    test_on: list[SignalDataset] | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> FusionResult:
    """Train fusion classifier on dataset, optionally evaluate cross-signal on test_on."""
    # 1. Build feature matrix: human=0, llm=1
    human_samples = dataset.human_samples
    llm_samples = dataset.llm_samples
    X_human = np.array([to_array(s.features) for s in human_samples])
    X_llm = np.array([to_array(s.features) for s in llm_samples])
    X = np.vstack([X_human, X_llm])
    y = np.array([0] * len(human_samples) + [1] * len(llm_samples), dtype=float)

    # 2. Stratified split
    X_train, X_test, y_train, y_test = _stratified_split(X, y, test_size=test_size, seed=seed)

    # 3. Fit classifier
    clf = FusionClassifier()
    clf.fit(X_train, y_train)

    # 4. Evaluate on test set
    scores_test = clf.predict_proba(X_test)
    y_pred_test = clf.predict(X_test)
    auc, accuracy, precision, recall, f1 = _compute_metrics(y_test, y_pred_test, scores_test)

    # 5. Feature weights (exclude bias term)
    feature_weights = {name: float(clf.weights[i]) for i, name in enumerate(FEATURE_NAMES)}

    # 6. Cross-signal evaluation
    cross_signal_results: list[CrossSignalResult] = []
    if test_on:
        for other_ds in test_on:
            other_human = other_ds.human_samples
            other_llm = other_ds.llm_samples
            X_other_human = np.array([to_array(s.features) for s in other_human])
            X_other_llm = np.array([to_array(s.features) for s in other_llm])
            X_other = np.vstack([X_other_human, X_other_llm])
            y_other = np.array([0] * len(other_human) + [1] * len(other_llm), dtype=float)
            scores_other = clf.predict_proba(X_other)
            y_pred_other = clf.predict(X_other)
            cross_auc = _auc_roc(y_other, scores_other)
            cross_acc = float(np.mean(y_other == y_pred_other))
            cross_signal_results.append(CrossSignalResult(
                signal_type_train=dataset.signal_type,
                signal_type_test=other_ds.signal_type,
                auc=cross_auc,
                accuracy=cross_acc,
            ))

    return FusionResult(
        signal_type=dataset.signal_type,
        n_train=len(X_train),
        n_test=len(X_test),
        auc=auc,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        feature_weights=feature_weights,
        cross_signal_results=cross_signal_results,
    )
