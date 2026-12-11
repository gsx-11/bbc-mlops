import pandas as pd

from src.validate import validate

CLASSES = ["business", "entertainment", "politics", "sport", "tech"]


def test_valid_data_passes():
    df = pd.DataFrame({"category": ["sport", "tech"], "text": ["match won", "new chip"]})
    report = validate(df, CLASSES)
    assert report["status"] == "passed" and report["n_failures"] == 0


def test_unknown_label_fails():
    df = pd.DataFrame({"category": ["sport", "astrology"], "text": ["match", "stars"]})
    report = validate(df, CLASSES)
    assert report["status"] == "failed"
    assert any(f["failure_case"] == "astrology" for f in report["failures"])


def test_empty_and_missing_text_fail():
    df = pd.DataFrame({"category": ["sport", "tech", "tech"], "text": ["ok", "   ", None]})
    report = validate(df, CLASSES)
    assert report["status"] == "failed"
    assert report["n_failures"] >= 2
