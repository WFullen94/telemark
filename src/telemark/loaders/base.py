from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class LoaderConfig:
    """Configuration for a signal loader."""
    max_samples: int = 10_000
    min_length: int = 6
    max_length: int = 200
    seed: int = 42


class SignalLoader(ABC):
    """Base class for human-generated signal loaders."""

    signal_type: str  # e.g. "password", "log_line", "commit_message"
    description: str  # human-readable description of the data source

    def __init__(self, config: LoaderConfig | None = None):
        self.config = config or LoaderConfig()

    @abstractmethod
    def load(self, source: str | Path) -> Iterator[str]:
        """Yield raw signal strings from source (file path or URL)."""
        ...

    def load_list(self, source: str | Path) -> list[str]:
        """Load all samples as a list, applying length filters and max_samples cap."""
        samples = []
        for s in self.load(source):
            s = s.strip()
            if self.config.min_length <= len(s) <= self.config.max_length:
                samples.append(s)
                if len(samples) >= self.config.max_samples:
                    break
        return samples
