"""telemark — statistical fingerprinting of LLM outputs in production telemetry."""

from __future__ import annotations

__version__ = "0.1.0"

from telemark.loaders import SignalLoader, LoaderConfig, PasswordLoader, LogLoader, CommitLoader
from telemark.features import FeatureVector, extract, to_array, FEATURE_NAMES
from telemark.dataset import Sample, SignalDataset
from telemark.generate import generate_samples, PROMPTS
from telemark.fusion import FusionClassifier, FusionResult, CrossSignalResult, train_and_evaluate
from telemark.mmd import MMDResult, mmd_test

__all__ = [
    "SignalLoader", "LoaderConfig",
    "PasswordLoader", "LogLoader", "CommitLoader",
    "FeatureVector", "extract", "to_array", "FEATURE_NAMES",
    "Sample", "SignalDataset",
    "generate_samples", "PROMPTS",
    "FusionClassifier", "FusionResult", "CrossSignalResult", "train_and_evaluate",
    "MMDResult", "mmd_test",
]
