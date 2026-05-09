from __future__ import annotations
import re
from pathlib import Path
from typing import Iterator
from .base import SignalLoader, LoaderConfig

# Strip common log prefixes: timestamps, log levels, process IDs
_PREFIX_RE = re.compile(
    r"^(?:"
    r"\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\s*|"  # ISO timestamps
    r"\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2}\s+[+-]\d{4}\s*|"  # Apache timestamps
    r"\w+\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+|"  # syslog
    r"(?:INFO|WARN|ERROR|DEBUG|TRACE|FATAL)\s*[:\-]?\s*|"  # log levels
    r"\[\d+\]\s*"  # PIDs
    r"){1,4}"
)


class LogLoader(SignalLoader):
    signal_type = "log_line"
    description = "Loghub system log files (HDFS, Apache, OpenStack, BGL, etc.)"

    def __init__(self, config: LoaderConfig | None = None, strip_prefix: bool = True):
        super().__init__(config)
        self.strip_prefix = strip_prefix

    def load(self, source: str | Path) -> Iterator[str]:
        path = Path(source)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if self.strip_prefix:
                    line = _PREFIX_RE.sub("", line).strip()
                if line:
                    yield line
