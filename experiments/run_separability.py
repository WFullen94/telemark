"""
Phase 1+2 empirical validation: do real human vs LLM samples separate?

Usage:
    # Generate LLM samples and run full analysis
    OPENAI_API_KEY=sk-... python experiments/run_separability.py

    # Use cached LLM samples if already generated
    python experiments/run_separability.py --no-generate

    # Specify providers
    python experiments/run_separability.py --providers openai,anthropic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from telemark.loaders import PasswordLoader, LogLoader, CommitLoader, LoaderConfig
from telemark.dataset import SignalDataset
from telemark.generate import generate_samples
from telemark.fusion import train_and_evaluate

DATA = Path(__file__).parent.parent / "data"
CACHE = Path(__file__).parent.parent / "data" / "llm_cache.json"

PROVIDERS = {
    "openai":    ("openai",    "gpt-4o-mini"),
    "anthropic": ("anthropic", "claude-haiku-4-5-20251001"),
    "ollama":    ("ollama",    "llama3"),
}

N_HUMAN   = 2000
N_LLM     = 200   # per provider — API calls are slow, keep reasonable


def load_human(cfg: LoaderConfig) -> dict[str, list[str]]:
    return {
        "password":      PasswordLoader(cfg).load_list(DATA / "passwords_human.txt"),
        "log_line":      LogLoader(cfg).load_list(DATA / "logs_human.log"),
        "commit_message": CommitLoader(cfg).load_list(DATA / "commits_human.jsonl"),
    }


def load_or_generate_llm(providers: list[str], signal_types: list[str], regenerate: bool) -> dict:
    """Returns {provider: {signal_type: [samples]}}. Caches to disk."""
    cache: dict = {}
    if CACHE.exists() and not regenerate:
        cache = json.loads(CACHE.read_text())
        print(f"  Loaded LLM cache from {CACHE} ({sum(len(v) for p in cache.values() for v in p.values())} total samples)")

    for pname in providers:
        provider, model = PROVIDERS[pname]
        if pname not in cache:
            cache[pname] = {}
        for sig in signal_types:
            if sig in cache[pname] and not regenerate:
                print(f"  Cache hit: {pname}/{sig} ({len(cache[pname][sig])} samples)")
                continue
            print(f"  Generating {N_LLM} {sig} samples from {pname}/{model}...")
            try:
                samples = generate_samples(sig, provider, model, n=N_LLM)
                cache[pname][sig] = samples
                CACHE.write_text(json.dumps(cache, indent=2))
                print(f"    → {len(samples)} samples, saved to cache")
            except Exception as e:
                print(f"    ERROR: {e}")
                cache[pname][sig] = []

    return cache


def run(providers: list[str], regenerate: bool) -> None:
    print("\n=== telemark Phase 1+2 Empirical Validation ===\n")

    cfg = LoaderConfig(max_samples=N_HUMAN, min_length=6, max_length=200)
    signal_types = ["password", "log_line", "commit_message"]

    print("Loading human data...")
    human = load_human(cfg)
    for sig, samples in human.items():
        print(f"  {sig}: {len(samples)} samples")

    print("\nLoading/generating LLM data...")
    llm_cache = load_or_generate_llm(providers, signal_types, regenerate)

    # Build datasets
    datasets: dict[str, SignalDataset] = {}
    for sig in signal_types:
        ds = SignalDataset(signal_type=sig)
        ds.add_many(human[sig], source="human")
        for pname in providers:
            for text in llm_cache.get(pname, {}).get(sig, []):
                ds.add(text, source="llm", provider=pname, model=PROVIDERS[pname][1])
        datasets[sig] = ds
        print(f"\n  {sig}: {len(ds.human_samples)} human, {len(ds.llm_samples)} LLM")

    # Phase 1: KS separability per signal type
    print("\n\n=== Phase 1: Per-Feature KS Separability ===")
    for sig, ds in datasets.items():
        if not ds.llm_samples:
            print(f"\n[{sig}] No LLM samples — skipping")
            continue
        print(f"\n[{sig}]")
        print(ds.separability_report())

    # Phase 1: MMD test
    print("\n\n=== Phase 1: MMD Tests (Human vs LLM) ===")
    for sig, ds in datasets.items():
        if not ds.llm_samples:
            continue
        try:
            result = ds.mmd_test(n_permutations=200, max_samples=500)
            print(f"  {sig:20s}  {result}")
        except Exception as e:
            print(f"  {sig}: ERROR {e}")

    # Phase 2: Fusion classifier per signal type
    print("\n\n=== Phase 2: Fusion Classifier (per signal type) ===")
    results = {}
    for sig, ds in datasets.items():
        if len(ds.llm_samples) < 20:
            print(f"\n[{sig}] Not enough LLM samples — skipping")
            continue
        print(f"\n[{sig}]")
        result = train_and_evaluate(ds)
        results[sig] = result
        print(result.report())

    # Phase 2: Cross-signal generalization
    if len(results) >= 2:
        print("\n\n=== Phase 2: Cross-Signal Generalization ===")
        sigs = list(results.keys())
        for i, sig_train in enumerate(sigs):
            ds_train = datasets[sig_train]
            test_datasets = [datasets[s] for s in sigs if s != sig_train and datasets[s].llm_samples]
            if not test_datasets:
                continue
            cross_result = train_and_evaluate(ds_train, test_on=test_datasets)
            for csr in cross_result.cross_signal_results:
                print(f"  train={csr.signal_type_train:20s}  test={csr.signal_type_test:20s}  AUC={csr.auc:.3f}")

    print("\n=== Done ===\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", default="openai",
                        help="Comma-separated: openai,anthropic,ollama")
    parser.add_argument("--regenerate", action="store_true",
                        help="Ignore cache and regenerate LLM samples")
    args = parser.parse_args()

    providers = [p.strip() for p in args.providers.split(",")]
    unknown = [p for p in providers if p not in PROVIDERS]
    if unknown:
        print(f"Unknown providers: {unknown}. Choose from: {list(PROVIDERS)}")
        sys.exit(1)

    run(providers, args.regenerate)
