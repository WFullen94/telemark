from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Iterator
from .base import SignalLoader, LoaderConfig

_MERGE_RE = re.compile(r"^(?:Merge|Revert|bump version|chore\(release\))", re.IGNORECASE)


class CommitLoader(SignalLoader):
    signal_type = "commit_message"
    description = "GitHub commit messages (GH Archive JSONL or plain text, one per line)"

    def __init__(self, config: LoaderConfig | None = None, skip_merges: bool = True):
        super().__init__(config)
        self.skip_merges = skip_merges

    def load(self, source: str | Path) -> Iterator[str]:
        path = Path(source)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Try GH Archive JSONL format first
                if line.startswith("{"):
                    try:
                        event = json.loads(line)
                        commits = event.get("payload", {}).get("commits", [])
                        for c in commits:
                            msg = c.get("message", "").split("\n")[0].strip()
                            if msg and not (self.skip_merges and _MERGE_RE.match(msg)):
                                yield msg
                    except (json.JSONDecodeError, KeyError):
                        # Fall through to plain text treatment
                        if not (self.skip_merges and _MERGE_RE.match(line)):
                            yield line
                else:
                    if not (self.skip_merges and _MERGE_RE.match(line)):
                        yield line
