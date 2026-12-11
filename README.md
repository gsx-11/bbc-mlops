# bbc-mlops

A reproducible MLOps chain for classifying BBC news articles into 5 topics
(business, entertainment, politics, sport, tech). Tools: **Git** (code + history),
**Hydra** (configuration), **DVC** (data + pipeline), **MLflow** (tracking), **Pandera** (data validation).

## Rebuild everything

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Commands are run from the repository root.

```bash
# 1. clone and install the environment (pinned in uv.lock / requirements.txt)
git clone <repo-url> bbc-mlops && cd bbc-mlops
uv sync --extra dev
source .venv/bin/activate

# 2. start MLflow (optional: without a server, runs fall back to a local sqlite:///mlflow.db)
docker compose up -d                       # or: mlflow server --host 127.0.0.1 --port 5000 \
                                           #     --backend-store-uri sqlite:///mlflow.db
export MLFLOW_TRACKING_URI=http://localhost:5000   # default; change if the port is taken

# 3. restore the data from the DVC remote (see "DVC remote" below)
dvc remote add -d --local localstore /path/to/unzipped/dvc-remote-bbc
dvc pull

# 4. rebuild the models
dvc repro
```

`dvc repro` runs `validate -> prepare -> features -> train@{logreg,naive_bayes} ->
evaluate@{logreg,naive_bayes}`, plus `lstm`, `wordclouds` and the final accuracy `gate`.
**The LSTM stage takes about 100 minutes on CPU** (original hyperparameters). The gate needs all metrics,
so for the fast classical chain only, use
`dvc repro evaluate@logreg evaluate@naive_bayes wordclouds`.
Run the tests with `pytest`.

## Layout

| Path | Role |
|---|---|
| `conf/` | Hydra config: `config.yaml`, `preprocess/{lemma,stem}`, `features/tfidf`, `model/{logreg,naive_bayes,lstm}` |
| `src/` | Stage code (`validate`, `prepare`, `features`, `train`, `train_lstm`, `evaluate`, `wordclouds`, `gate`) and helpers (`tracking`, `reporting`, `preprocessing`) |
| `dvc.yaml`, `dvc.lock` | Pipeline definition and its locked state |
| `data/raw/bbc-text.csv.dvc` | Pointer to the raw data (the data itself is not in Git) |
| `scripts/` | `make_data_v2.py` (build data v2), `run_experiments.sh` |
| `tests/` | pytest suite |
| `docker-compose.yml` | MLflow tracking server |

Stages are run as modules: `python -m src.train model=logreg model.C=5`.

## Configuration (Hydra)

Every value lives in `conf/`. Override from the command line, or sweep:

```bash
python -m src.train model=naive_bayes model.alpha=0.5
python -m src.train -m model=logreg model.C=0.5,2,10       # Hydra multirun
```

**Hydra <-> DVC link:** the Hydra YAML files are the DVC `params:` files. Each stage in `dvc.yaml` lists
the exact files/keys it reads (e.g. `train@logreg` depends on `conf/model/logreg.yaml`, `prepare` on
`seed`, `data.test_size` and `conf/preprocess/*.yaml`). Changing a value reruns only the stages that read it.
To change a parameter *with* DVC tracking use `dvc exp run -S conf/model/logreg.yaml:C=5 evaluate@logreg`.

## Data versions and DVC remote

* `data-v1`: original 2,225 articles. `data-v2` (current): 99 exact duplicate texts removed (2,126 rows).
* Switch versions: `git checkout data-v1 -- data/raw/bbc-text.csv.dvc && dvc checkout data/raw/bbc-text.csv.dvc`
  (and `git checkout HEAD -- data/raw/bbc-text.csv.dvc && dvc checkout` to return).
* The remote is a local folder (`dvc-remote-bbc/`, delivered as a zip). Its path is *not* in Git: it is set
  per machine in `.dvc/config.local` (step 3 above). BERT is not part of the pipeline and not in the remote.

## Tracking and traceability (MLflow)

Each `evaluate` / `lstm` run logs the flattened Hydra config, accuracy and macro F1, the confusion matrix,
the resolved Hydra config and the model, plus these **tags**: `git_commit`, `git_branch`, `git_dirty`
(uncommitted code/config) and `data_hash` (md5 from `data/raw/bbc-text.csv.dvc`). To trace a run:

```bash
git checkout <git_commit tag>      # exact code and config
dvc pull                           # the .dvc file at that commit points to the data with md5 = data_hash tag
```

If the MLflow server is unreachable the run is stored in `sqlite:///mlflow.db` and the pipeline still succeeds.

## Validation and quality gate

* `validate` (Pandera): non-empty text, label in the 5 classes, no nulls. On failure the stage exits non-zero,
  the pipeline stops before any training, and the report is saved in `reports/validation.json`.
* `gate`: fails if the best test accuracy is below `gate.min_accuracy` (0.93, see `conf/config.yaml`).

## Experiments

`scripts/run_experiments.sh` runs the classical-model experiments with `dvc exp run -S` (3 values of `C`,
3 values of `alpha`, stemming vs lemmatisation, data v1 vs v2). Compare with `dvc exp show`,
`dvc metrics diff` and the MLflow UI.

## Known limitations

* The original LSTM code does not reach the 99.22% reference on this split (about 87-88%, overfitting); the
  early-stopping validation set is taken from the training split, not the test set, to avoid leakage.
* The pipeline default is `preprocess=lemma`; stemming is evaluated through `dvc exp run -S`.
* MLflow's default URI is `http://localhost:5000`; set `MLFLOW_TRACKING_URI` if another server uses that port.
