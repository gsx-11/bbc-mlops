"""Text cleaning shared by the pipeline stages (ported from the original Main_ML.py)."""
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from textblob import Word

_TOKENIZER = RegexpTokenizer(r"\w+")
_STEMMER = SnowballStemmer("english")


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
