# BBC news classification

Classifies BBC articles into five topics with Logistic Regression, Naive Bayes and an LSTM.
Git for the history, Hydra for the configuration, DVC for the data and pipeline, MLflow for the runs,
Pandera for the data checks.

## Rebuild

Needs Git and Python 3.12, no GPU. Run everything from the repository root.

1. Clone and install (or `uv sync`)

   ```bash
   git clone <repository or unzipped folder> bbc-mlops-copy
   cd bbc-mlops-copy
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Start MLflow in a second terminal (optional)

   ```bash
   source .venv/bin/activate
   mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
   ```

   or `docker compose up -d`.

   Without a server, runs go to the local `mlflow.db`. Set `MLFLOW_TRACKING_URI` to use another server.

3. Restore the data: unzip `dvc-remote.zip` outside the repository, then

   ```bash
   dvc remote add -d --local storage /absolute/path/to/dvc-remote
   dvc pull
   ```

4. Rebuild the models

   ```bash
   dvc repro        # up to date after a pull
   dvc repro -f     # recompute everything, about 2 minutes
   git diff --stat  # empty if the results are identical
   dvc metrics show
   ```

   On another processor the last digits of the LSTM may differ.

## Usage

```bash
python src/train.py model=logreg model.C=2
python src/train.py --multirun model=naive_bayes model.alpha=0.01,0.1
dvc exp run -S 'conf/preprocessing/default.yaml:normalization=stem'
dvc exp show
pytest
```

## Versions

| Tag         | Content                                                                  |
| ----------- | ------------------------------------------------------------------------ |
| `data-v1`   | original file, 2225 articles                                             |
| `data-v2`   | exact copies removed, 2126 articles                                      |
| `data-v3`   | near-identical copies removed with `src/deduplicate.py`, 2122 articles   |
| `baseline`  | first pipeline                                                           |
| `models-v1` | Logistic Regression and Naive Bayes, default hyperparameters, data v2    |
| `models-v2` | tuned models and LSTM, data v3                                           |
| `final`     | submitted version                                                        |

Switch with `git checkout <tag>` then `dvc checkout` (`dvc pull` on a fresh clone).
At `models-v1`, DVC reports missing LSTM files: that version never trained one.

`legacy/` holds the original scripts. BERT was not run.
