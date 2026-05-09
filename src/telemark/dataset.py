from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal
import numpy as np
from scipy import stats

from .features import FeatureVector, extract, to_array, FEATURE_NAMES


Source = Literal["human", "llm"]


@dataclass
class Sample:
    text: str
    source: Source
    provider: str | None = None   # e.g. "openai", "anthropic", "ollama"
    model: str | None = None      # e.g. "gpt-4o-mini", "claude-haiku"
    features: FeatureVector = field(default_factory=FeatureVector)

    def __post_init__(self):
        self.features = extract(self.text)


@dataclass
class SignalDataset:
    signal_type: str
    samples: list[Sample] = field(default_factory=list)

    def add(self, text: str, source: Source, provider: str | None = None, model: str | None = None) -> None:
        self.samples.append(Sample(text=text, source=source, provider=provider, model=model))

    def add_many(self, texts: list[str], source: Source, provider: str | None = None, model: str | None = None) -> None:
        for t in texts:
            self.add(t, source, provider, model)

    @property
    def human_samples(self) -> list[Sample]:
        return [s for s in self.samples if s.source == "human"]

    @property
    def llm_samples(self) -> list[Sample]:
        return [s for s in self.samples if s.source == "llm"]

    def _feature_matrix(self, samples: list[Sample]) -> np.ndarray:
        return np.array([to_array(s.features) for s in samples])

    def ks_tests(self) -> dict[str, tuple[float, float]]:
        """Per-feature two-sample KS test: human vs all LLM. Returns {feature: (statistic, p_value)}."""
        human = self._feature_matrix(self.human_samples)
        llm   = self._feature_matrix(self.llm_samples)
        if len(human) == 0 or len(llm) == 0:
            return {}
        results = {}
        for i, name in enumerate(FEATURE_NAMES):
            stat, p = stats.ks_2samp(human[:, i], llm[:, i])
            results[name] = (float(stat), float(p))
        return results

    def mmd_test(self, n_permutations: int = 200, max_samples: int = 500) -> "MMDResult":
        """MMD test between human and LLM feature distributions."""
        from .mmd import mmd_test as _mmd_test, MMDResult
        human = self._feature_matrix(self.human_samples[:max_samples])
        llm = self._feature_matrix(self.llm_samples[:max_samples])
        if len(human) == 0 or len(llm) == 0:
            raise ValueError("Need both human and LLM samples for MMD test")
        return _mmd_test(human, llm, n_permutations=n_permutations)

    def separability_report(self) -> str:
        """Human-readable report of which features best separate human from LLM."""
        ks = self.ks_tests()
        if not ks:
            return "No data."
        lines = [
            f"Signal type: {self.signal_type}",
            f"Human samples: {len(self.human_samples)}  LLM samples: {len(self.llm_samples)}",
            "",
            f"{'Feature':<22} {'KS stat':>8} {'p-value':>12} {'significant':>12}",
            "-" * 58,
        ]
        for name, (stat, p) in sorted(ks.items(), key=lambda x: -x[1][0]):
            sig = "YES" if p < 0.05 else "no"
            lines.append(f"{name:<22} {stat:>8.4f} {p:>12.2e} {sig:>12}")
        return "\n".join(lines)
