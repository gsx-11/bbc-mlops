from pathlib import Path

import joblib
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def build(cfg, seed):
    if cfg.name == "naive_bayes":
        return MultinomialNB(alpha=cfg.alpha)
    # scikit-learn 1.10 deprecates C, alpha = 1 / C
    return LogisticRegression(alpha=1 / cfg.C, max_iter=cfg.max_iter, random_state=seed)


def fit_predict(cfg, train, test, output):
    features = Path(cfg.paths.features_dir)
    x_train, y_train = sp.load_npz(features / "train.npz"), train["label"].to_numpy()
    model = build(cfg.model, cfg.seed)
    folds = StratifiedKFold(cfg.model.cv_folds, shuffle=True, random_state=cfg.seed)
    scores = cross_val_score(
        model, x_train, y_train, cv=folds, scoring="f1_macro", n_jobs=cfg.model.cv_folds
    )
    model.fit(x_train, y_train)
    vectorizer = joblib.load(features / "vectorizer.joblib")
    joblib.dump(Pipeline([("tfidf", vectorizer), ("classifier", model)]), output / "model.joblib")
    proba = model.predict_proba(sp.load_npz(features / "test.npz"))
    return model.classes_, proba, float(scores.mean()), []
