#!/usr/bin/env bash
# Experiments for the report (classical models). Run from the repo root with the venv on PATH.
# Each experiment is a `dvc exp run -S ...`; evaluate stages also log to MLflow.
# The workspace is reset after every experiment so they stay independent.
set -euo pipefail

# The LSTM stage is deliberately excluded (slow; run it separately with `dvc repro lstm`).
STAGES="validate prepare features train@logreg train@naive_bayes evaluate@logreg evaluate@naive_bayes wordclouds"
reset() { git checkout -q -- conf dvc.lock metrics; dvc checkout -q $STAGES; }
run() { local name=$1; shift; dvc exp run -n "$name" "$@"; reset; }

# Hyperparameters
for C in 0.5 10 50; do
  run "logreg-C$C" -S "conf/model/logreg.yaml:C=$C" evaluate@logreg
done
for A in 0.1 0.5 2.0; do
  run "nb-alpha$A" -S "conf/model/naive_bayes.yaml:alpha=$A" evaluate@naive_bayes
done

# Preprocessing: stemming instead of lemmatisation (preprocess=lemma is the pipeline default)
run "prep-stem-logreg" -S conf/preprocess/lemma.yaml:method=stem evaluate@logreg
run "prep-stem-nb" -S conf/preprocess/lemma.yaml:method=stem evaluate@naive_bayes

# Data versions: v1 (with duplicates) instead of v2
git checkout -q data-v1 -- data/raw/bbc-text.csv.dvc
dvc checkout -q data/raw/bbc-text.csv.dvc
run "data-v1-logreg" evaluate@logreg
run "data-v1-nb" evaluate@naive_bayes
git checkout -q HEAD -- data/raw/bbc-text.csv.dvc
dvc checkout -q data/raw/bbc-text.csv.dvc $STAGES
