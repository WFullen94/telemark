"""Tests for feature extraction."""
import math
import pytest
from telemark.features import extract, to_array, FEATURE_NAMES, FeatureVector, _shannon_entropy


def test_shannon_entropy_uniform():
    # 4 equal chars → entropy = 2 bits
    e = _shannon_entropy(["a", "b", "c", "d"])
    assert e == pytest.approx(2.0)


def test_shannon_entropy_single():
    e = _shannon_entropy(["a", "a", "a"])
    assert e == pytest.approx(0.0)


def test_shannon_entropy_empty():
    assert _shannon_entropy([]) == pytest.approx(0.0)


def test_extract_returns_feature_vector():
    fv = extract("hello world")
    assert isinstance(fv, FeatureVector)


def test_extract_length():
    fv = extract("hello")
    assert fv.length == 5


def test_extract_frac_alpha():
    fv = extract("abc123")
    assert fv.frac_alpha == pytest.approx(0.5)


def test_extract_frac_digit():
    fv = extract("abc123")
    assert fv.frac_digit == pytest.approx(0.5)


def test_extract_frac_upper():
    fv = extract("ABCabc")
    assert fv.frac_upper == pytest.approx(0.5)


def test_extract_unique_char_ratio_all_unique():
    fv = extract("abcd")
    assert fv.unique_char_ratio == pytest.approx(1.0)


def test_extract_unique_char_ratio_all_same():
    fv = extract("aaaa")
    assert fv.unique_char_ratio == pytest.approx(0.25)


def test_extract_starts_with_capital():
    assert extract("Hello").starts_with_capital is True
    assert extract("hello").starts_with_capital is False


def test_extract_ends_with_punct():
    assert extract("Hello.").ends_with_punct is True
    assert extract("Hello").ends_with_punct is False


def test_extract_has_number():
    assert extract("abc1").has_number is True
    assert extract("abc").has_number is False


def test_extract_has_special():
    assert extract("abc!").has_special is True
    assert extract("abc").has_special is False


def test_extract_entropy_all_same_chars():
    fv = extract("aaaa")
    assert fv.char_entropy == pytest.approx(0.0)


def test_extract_high_entropy_random():
    fv = extract("aB3!xZ9@")
    assert fv.char_entropy > 2.0


def test_to_array_length():
    fv = extract("hello world")
    arr = to_array(fv)
    assert len(arr) == len(FEATURE_NAMES)


def test_to_array_all_floats():
    arr = to_array(extract("test123"))
    assert all(isinstance(x, float) for x in arr)


def test_empty_string():
    fv = extract("")
    assert fv.length == 0
    arr = to_array(fv)
    assert len(arr) == len(FEATURE_NAMES)


def test_type_token_ratio_all_unique_words():
    fv = extract("one two three four")
    assert fv.type_token_ratio == pytest.approx(1.0)


def test_type_token_ratio_repeated_words():
    fv = extract("the the the")
    assert fv.type_token_ratio == pytest.approx(1/3)


def test_avg_word_length():
    fv = extract("hi there")
    assert fv.avg_word_length == pytest.approx(3.5)
