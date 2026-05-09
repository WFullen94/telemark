# telemark

Statistical fingerprinting of LLM outputs in production telemetry.

LLMs sample from compressed probability distributions — their outputs are statistically smoother than human-generated content. `telemark` detects and attributes this signal across structured short-string telemetry: passwords, log lines, commit messages, API payloads, and more.

Motivated by [GitGuardian's finding](https://blog.gitguardian.com/the-bot-fingerprint-detecting-llm-passwords/) that LLM-generated passwords are statistically distinguishable from human ones. `telemark` generalises that result across signal types and adds provider attribution.

---

## What it does

- **Detects** whether a sample was LLM-generated using 16 statistical features (entropy, burstiness, character class distributions, lexical regularity)
- **Attributes** to provider (OpenAI, Anthropic, Ollama) via a fusion classifier
- **Proves separability** with two-sample KS tests and Maximum Mean Discrepancy (MMD) with permutation p-values
- **Tests cross-signal transfer**: fingerprints learned on passwords generalise zero-shot to log lines and commit messages

---

## Quickstart

```bash
pip install -e ".[dev]"

# Run the Phase 1+2 empirical validation
# (downloads LLM samples via API, caches to disk)
OPENAI_API_KEY=sk-... python experiments/run_separability.py

# Multiple providers
OPENAI_API_KEY=sk-... ANTHROPIC_API_KEY=sk-ant-... \
  python experiments/run_separability.py --providers openai,anthropic
```

---

## Human data sources

Download and place in `data/` (git-ignored):

| Signal type | Source | File |
|---|---|---|
| Passwords | [SecLists 10k](https://github.com/danielmiessler/SecLists/blob/master/Passwords/Common-Credentials/10k-most-common.txt) | `data/passwords_human.txt` |
| Log lines | [Loghub Apache_2k](https://github.com/logpai/loghub/blob/master/Apache/Apache_2k.log) | `data/logs_human.log` |
| Commit messages | [GH Archive](https://www.gharchive.org/) JSONL (PushEvents) | `data/commits_human.jsonl` |

---

## API

```python
from telemark.loaders import PasswordLoader, LoaderConfig
from telemark.dataset import SignalDataset
from telemark.generate import generate_samples
from telemark.fusion import train_and_evaluate

# Load human samples
cfg = LoaderConfig(max_samples=5000)
human = PasswordLoader(cfg).load_list("data/passwords_human.txt")

# Build dataset
ds = SignalDataset(signal_type="password")
ds.add_many(human, source="human")

# Add LLM samples (requires OPENAI_API_KEY)
llm = generate_samples("password", provider="openai", model="gpt-4o-mini", n=200)
ds.add_many(llm, source="llm", provider="openai", model="gpt-4o-mini")

# Phase 1: per-feature KS separability
print(ds.separability_report())

# Phase 1: MMD test
print(ds.mmd_test(n_permutations=200))

# Phase 2: fusion classifier
result = train_and_evaluate(ds)
print(result.report())
```

### Adding a new signal type

Subclass `SignalLoader` and add a prompt to `generate.PROMPTS`:

```python
from telemark.loaders.base import SignalLoader

class ErrorMessageLoader(SignalLoader):
    signal_type = "error_message"
    description = "Stack Overflow / GitHub Issues error messages"

    def load(self, source):
        with open(source) as f:
            for line in f:
                if line.strip():
                    yield line.strip()
```

---

## Project phases

| Phase | Status | Description |
|---|---|---|
| 1 | ✅ | Loaders (passwords, logs, commits), 16-feature extractor, KS separability tests |
| 2 | ✅ | Logistic regression fusion classifier, MMD test, cross-signal generalization |
| 3 | 🔜 | Provider attribution (multi-class: OpenAI vs Anthropic vs Ollama) |
| 4 | 🔜 | Adversarial robustness — can a system prompt defeat the fingerprint? |
| 5 | 🔜 | Production integration — streaming detector, GitHub Action, SIEM output |

---

## Research context

The key statistical claim: individual features achieve >70% AUC on structured short strings (the GitGuardian finding generalises), and feature fusion further improves this. The novel contribution is **cross-signal transfer**: fingerprints trained on one signal type (e.g. passwords) generalise zero-shot to another (e.g. log lines), suggesting a shared underlying statistical property of LLM outputs rather than signal-specific artefacts.

Related work:
- [Short-PHD](https://arxiv.org/abs/2504.02873) — topological detection of short LLM text
- [LLMs Have Rhythm](https://arxiv.org/abs/2502.20589) — timing-based fingerprinting
- [Detecting Stylistic Fingerprints](https://arxiv.org/abs/2503.01659) — provider attribution for long-form text
- [DA-MTL](https://arxiv.org/abs/2508.14190) — joint detection + attribution

---

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v
```
