from __future__ import annotations
from pathlib import Path
from typing import Iterator
from .base import SignalLoader, LoaderConfig


class PasswordLoader(SignalLoader):
    signal_type = "password"
    description = "RockYou / SecLists breach password lists (one password per line)"

    def __init__(self, config: LoaderConfig | None = None):
        # Default min_length=1 so we don't silently drop short passwords;
        # callers can override via LoaderConfig(min_length=N).
        super().__init__(config or LoaderConfig(min_length=1))

    def load(self, source: str | Path) -> Iterator[str]:
        path = Path(source)
        seen = set()
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                pw = line.rstrip("\n")
                if pw and pw.isprintable() and pw not in seen:
                    seen.add(pw)
                    yield pw
