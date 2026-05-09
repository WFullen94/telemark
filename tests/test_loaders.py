"""Tests for signal loaders."""
import json
import pytest
from pathlib import Path
from telemark.loaders import PasswordLoader, LogLoader, CommitLoader, LoaderConfig


# ---------------------------------------------------------------------------
# PasswordLoader
# ---------------------------------------------------------------------------

def test_password_loader_basic(tmp_path):
    f = tmp_path / "pw.txt"
    f.write_text("hunter2\npassword123\nqwerty\n")
    loader = PasswordLoader()
    samples = loader.load_list(str(f))
    assert samples == ["hunter2", "password123", "qwerty"]


def test_password_loader_deduplicates(tmp_path):
    f = tmp_path / "pw.txt"
    f.write_text("abc\nabc\ndef\n")
    samples = PasswordLoader().load_list(str(f))
    assert samples == ["abc", "def"]


def test_password_loader_filters_nonprintable(tmp_path):
    f = tmp_path / "pw.txt"
    f.write_bytes(b"ok\n\x00bad\nfine\n")
    samples = PasswordLoader().load_list(str(f))
    assert "ok" in samples
    assert "fine" in samples
    assert all("\x00" not in s for s in samples)


def test_password_loader_min_length(tmp_path):
    f = tmp_path / "pw.txt"
    f.write_text("ab\nabcdef\n")
    cfg = LoaderConfig(min_length=5)
    samples = PasswordLoader(cfg).load_list(str(f))
    assert samples == ["abcdef"]


def test_password_loader_max_samples(tmp_path):
    f = tmp_path / "pw.txt"
    f.write_text("\n".join(f"pw{i}" for i in range(100)))
    cfg = LoaderConfig(max_samples=10, min_length=1)
    samples = PasswordLoader(cfg).load_list(str(f))
    assert len(samples) == 10


# ---------------------------------------------------------------------------
# LogLoader
# ---------------------------------------------------------------------------

def test_log_loader_basic(tmp_path):
    f = tmp_path / "test.log"
    f.write_text("2024-01-01T00:00:00Z INFO Connection established\n")
    loader = LogLoader(strip_prefix=True)
    samples = loader.load_list(str(f))
    assert len(samples) == 1
    assert "Connection established" in samples[0]


def test_log_loader_skips_blank(tmp_path):
    f = tmp_path / "test.log"
    f.write_text("msg one\n\nmsg two\n")
    samples = LogLoader(LoaderConfig(min_length=1)).load_list(str(f))
    assert len(samples) == 2


def test_log_loader_skips_comments(tmp_path):
    f = tmp_path / "test.log"
    f.write_text("# header\nmsg one\n")
    samples = LogLoader(LoaderConfig(min_length=1)).load_list(str(f))
    assert samples == ["msg one"]


def test_log_loader_no_strip(tmp_path):
    f = tmp_path / "test.log"
    line = "2024-01-01T00:00:00Z INFO hello\n"
    f.write_text(line)
    loader = LogLoader(strip_prefix=False)
    samples = loader.load_list(str(f))
    assert "2024" in samples[0]


# ---------------------------------------------------------------------------
# CommitLoader
# ---------------------------------------------------------------------------

def test_commit_loader_plain_text(tmp_path):
    f = tmp_path / "commits.txt"
    f.write_text("fix: handle null pointer\nadd feature X\n")
    samples = CommitLoader().load_list(str(f))
    assert "fix: handle null pointer" in samples
    assert "add feature X" in samples


def test_commit_loader_skips_merge(tmp_path):
    f = tmp_path / "commits.txt"
    f.write_text("fix: something\nMerge branch main\nadd feature\n")
    samples = CommitLoader(skip_merges=True).load_list(str(f))
    assert all("Merge" not in s for s in samples)


def test_commit_loader_gharchive_jsonl(tmp_path):
    f = tmp_path / "events.jsonl"
    event = {
        "type": "PushEvent",
        "payload": {
            "commits": [
                {"message": "fix: null pointer\n\nLonger description"},
                {"message": "Merge branch main"},
            ]
        }
    }
    f.write_text(json.dumps(event) + "\n")
    samples = CommitLoader(skip_merges=True).load_list(str(f))
    assert samples == ["fix: null pointer"]


def test_commit_loader_gharchive_multiple_events(tmp_path):
    f = tmp_path / "events.jsonl"
    events = [
        {"payload": {"commits": [{"message": "feat: add X"}]}},
        {"payload": {"commits": [{"message": "fix: broken Y"}]}},
    ]
    f.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    samples = CommitLoader().load_list(str(f))
    assert len(samples) == 2
