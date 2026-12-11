"""Text cleaning shared by the pipeline stages (ported from the original Main_ML.py)."""
from collections import Counter

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from textblob import Word

_TOKENIZER = RegexpTokenizer(r"\w+")
_STEMMER = SnowballStemmer("english")


class WordIndexer:
    """Frequency-ranked word index (index 0 = padding). Replaces keras' removed Tokenizer."""

    def __init__(self, num_words: int):
        self.num_words = num_words
        self.index: dict[str, int] = {}

    def fit(self, texts) -> "WordIndexer":
        counts = Counter(w for t in texts for w in t.split())
        self.index = {w: i + 1 for i, (w, _) in enumerate(counts.most_common(self.num_words - 1))}
        return self

    def transform(self, texts, maxlen: int) -> np.ndarray:
        """Word ids, out-of-vocabulary words dropped, pre-padded / pre-truncated to maxlen."""
        out = np.zeros((len(texts), maxlen), dtype="int32")
        for row, text in enumerate(texts):
            ids = [self.index[w] for w in text.split() if w in self.index][-maxlen:]
            if ids:
                out[row, -len(ids):] = ids
        return out


def ensure_nltk() -> None:
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)


def build_stopwords(keep: list[str]) -> set[str]:
    """English stop words minus the ones listed in `keep`."""
    ensure_nltk()
    keep_set = set(keep)
    return {w for w in stopwords.words("english") if w not in keep_set}


def clean_text(text: str, method: str, stop: set[str], min_token_len: int) -> str:
    """Lowercase, tokenize, drop stop words and short tokens, then lemmatize or stem."""
    tokens = _TOKENIZER.tokenize(str(text).lower())
    tokens = [t for t in tokens if t not in stop and len(t) >= min_token_len]
    if method == "lemma":
        tokens = [Word(t).lemmatize() for t in tokens]
    elif method == "stem":
        tokens = [_STEMMER.stem(t) for t in tokens]
    else:
        raise ValueError(f"unknown preprocessing method: {method!r} (use 'lemma' or 'stem')")
    return " ".join(tokens)
