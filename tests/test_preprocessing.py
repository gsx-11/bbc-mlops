import numpy as np
import pytest

from src.preprocessing import WordIndexer, build_stopwords, clean_text

KEEP = ["not", "no"]


@pytest.fixture(scope="module")
def stop():
    return build_stopwords(KEEP)


def test_stopwords_removed_but_kept_words_survive(stop):
    out = clean_text("The cat is not at the house", "lemma", stop, 2)
    assert "the" not in out.split()
    assert "not" in out.split()


def test_short_tokens_dropped_and_lowercased(stop):
    assert clean_text("A B Sport", "lemma", stop, 2) == "sport"


def test_lemma_vs_stem_differ(stop):
    assert clean_text("running dogs", "lemma", stop, 2) != clean_text("running dogs", "stem", stop, 2)
    assert clean_text("dogs", "lemma", stop, 2) == "dog"
    assert clean_text("running", "stem", stop, 2) == "run"


def test_unknown_method_raises(stop):
    with pytest.raises(ValueError):
        clean_text("text", "bogus", stop, 2)


def test_word_indexer_vocab_padding_and_oov():
    idx = WordIndexer(num_words=4).fit(["a a a b b c d"])
    # num_words=4 keeps the 3 most frequent words (indices 1..3), 0 is padding
    assert idx.index == {"a": 1, "b": 2, "c": 3}
    out = idx.transform(["a b zzz", ""], maxlen=4)
    assert out.shape == (2, 4)
    assert out[0].tolist() == [0, 0, 1, 2]  # OOV dropped, pre-padded
    assert out[1].tolist() == [0, 0, 0, 0]


def test_word_indexer_pre_truncates():
    idx = WordIndexer(num_words=10).fit(["a b c d e"])
    out = idx.transform(["a b c d e"], maxlen=3)
    assert np.array_equal(out[0], [idx.index[w] for w in "cde"])
