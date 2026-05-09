from __future__ import annotations
import math
import re
import string
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class FeatureVector:
    """All features computed for a single signal sample."""
    # Entropy features
    char_entropy: float = 0.0          # Shannon entropy over character distribution
    bigram_entropy: float = 0.0        # Shannon entropy over character bigrams
    # Length features
    length: int = 0
    # Character class distribution
    frac_alpha: float = 0.0
    frac_digit: float = 0.0
    frac_upper: float = 0.0
    frac_special: float = 0.0
    frac_space: float = 0.0
    # Lexical features
    unique_char_ratio: float = 0.0     # unique chars / total chars (compression proxy)
    type_token_ratio: float = 0.0      # unique words / total words
    avg_word_length: float = 0.0
    # Structural features
    starts_with_capital: bool = False
    ends_with_punct: bool = False
    has_number: bool = False
    has_special: bool = False
    # Burstiness / regularity
    char_freq_std: float = 0.0         # std of character frequency distribution


def _shannon_entropy(seq: list) -> float:
    if not seq:
        return 0.0
    counts = Counter(seq)
    n = len(seq)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract(s: str) -> FeatureVector:
    """Extract all features from a single signal string."""
    fv = FeatureVector()
    if not s:
        return fv

    chars = list(s)
    n = len(chars)
    fv.length = n

    # Entropy
    fv.char_entropy = _shannon_entropy(chars)
    bigrams = [s[i:i+2] for i in range(len(s) - 1)]
    fv.bigram_entropy = _shannon_entropy(bigrams)

    # Character class fractions
    fv.frac_alpha   = sum(c.isalpha() for c in chars) / n
    fv.frac_digit   = sum(c.isdigit() for c in chars) / n
    fv.frac_upper   = sum(c.isupper() for c in chars) / n
    fv.frac_special = sum(c in string.punctuation for c in chars) / n
    fv.frac_space   = sum(c.isspace() for c in chars) / n

    # Lexical
    fv.unique_char_ratio = len(set(chars)) / n
    words = s.split()
    if words:
        fv.type_token_ratio = len(set(words)) / len(words)
        fv.avg_word_length  = sum(len(w) for w in words) / len(words)

    # Structural
    fv.starts_with_capital = chars[0].isupper() if chars else False
    fv.ends_with_punct     = chars[-1] in string.punctuation if chars else False
    fv.has_number          = any(c.isdigit() for c in chars)
    fv.has_special         = any(c in string.punctuation for c in chars)

    # Burstiness: std of per-character frequency
    import numpy as np
    freq = [count / n for count in Counter(chars).values()]
    fv.char_freq_std = float(np.std(freq))

    return fv


def to_array(fv: FeatureVector) -> list[float]:
    """Convert FeatureVector to a flat numeric list for statistical tests."""
    return [
        fv.char_entropy,
        fv.bigram_entropy,
        float(fv.length),
        fv.frac_alpha,
        fv.frac_digit,
        fv.frac_upper,
        fv.frac_special,
        fv.frac_space,
        fv.unique_char_ratio,
        fv.type_token_ratio,
        fv.avg_word_length,
        float(fv.starts_with_capital),
        float(fv.ends_with_punct),
        float(fv.has_number),
        float(fv.has_special),
        fv.char_freq_std,
    ]


FEATURE_NAMES = [
    "char_entropy", "bigram_entropy", "length",
    "frac_alpha", "frac_digit", "frac_upper", "frac_special", "frac_space",
    "unique_char_ratio", "type_token_ratio", "avg_word_length",
    "starts_with_capital", "ends_with_punct", "has_number", "has_special",
    "char_freq_std",
]
