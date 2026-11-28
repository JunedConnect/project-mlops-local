# project-mlops-local

A small MLOps project that runs on one machine. It trains a model to predict California house prices, tracks every training run, keeps a registry of model versions, serves the chosen version over an API, and checks for data drift.

## What it does

- **Trains** a scikit-learn RandomForest on the California housing dataset.
- **Tracks** every run in MLflow (settings, scores and the saved model), with Postgres as the database and a Docker volume for the model files.
- **Registers** each trained model as a new version of `housing-price-model`, and moves aliases (`staging`, `production`) between versions with two small scripts.
- **Serves** the version that holds the `production` alias with FastAPI, in a Docker container.
- **Checks for drift** with Evidently, by comparing the training data with a shifted copy and saving an HTML report.

## Architecture

Three containers run in Docker Compose. The scripts in `src/` run on your machine and talk to MLflow on port 5000. The API loads its model from MLflow, so it never reads model files directly.

| Service | Image | Purpose |
|---|---|---|
| `postgres` | `postgres:19` | Stores MLflow's runs, metrics and registry |
| `mlflow` | `ghcr.io/mlflow/mlflow:v3.18.0-full` | Tracking server, model registry and artifact storage |
| `fast-api` | built from `fast-api/dockerfile` | Serves predictions |

## Model lifecycle

1. `train.py` trains a model and logs it. Every run adds a new version of `housing-price-model`.
2. `promote_staging.py` compares all versions by `test_rmse` and gives the `staging` alias to the best one.
3. `promote_production.py --version N` moves the `production` alias to version N. Only the staging version, or a version tagged `archived`, is allowed.
4. The version that was replaced is tagged `status=archived`, so it can be rolled back to later.
5. The API is restarted and loads whichever version holds `production`.

## Getting started

You need Docker, [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

**1. Set up the environment file and install the packages**

    cp .env.example .env
    uv sync

Edit `.env` and set your own Postgres password.

**2. Start Postgres and MLflow**

    docker compose up -d postgres mlflow

The MLflow UI is at http://localhost:5000 (or the `MLFLOW_PORT` you chose).

**3. Train a few models**

    uv run python src/train.py --n-estimators 50 --max-depth 10
    uv run python src/train.py --n-estimators 100 --max-depth 20
    uv run python src/train.py --n-estimators 200 --max-depth 30

**4. Promote a model**

First, give the `staging` alias to the best model:

    uv run python src/promote_staging.py

It prints every version with its `test_rmse`, lowest first, and ends with a line like `Alias 'staging' now points to version 2`. That is the version it recommends.

Then put that version into production. Replace `N` with the number from that last line:

    uv run python src/promote_production.py --version N

For example, if staging points to version 2, run it with `--version 2`. The first time, there is no old production version to archive.

**5. Start the API**

    docker compose up -d --build fast-api

The API needs a version with the `production` alias, so start it after step 4. After promoting a new version later, restart it with `docker compose restart fast-api`.

**6. Ask for a prediction**

    curl -X POST http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"MedInc": 8.3252, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02,
           "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}'

The response looks like `{"prediction": 4.24}`. Prices are in units of $100,000, so 4.24 means about $424,000. Interactive docs are at http://localhost:8000/docs and a health check is at http://localhost:8000/health.

**7. Run the drift check**

    uv run python src/drift_check.py

Open `drift_report.html` in your browser. `MedInc` and `HouseAge` are flagged as drifted.

## Project structure

```
.
├── docker-compose.yml          postgres, mlflow and fast-api
├── .env.example                copy to .env and fill in
├── data/
│   ├── reference.csv           California housing data, unchanged
│   └── drifted.csv             same rows, MedInc doubled and HouseAge plus 20
├── fast-api/
│   ├── serve.py                the API (/predict and /health)
│   ├── dockerfile
│   └── requirements.txt
└── src/
    ├── train.py                trains and logs a model
    ├── promote_staging.py      gives the staging alias to the lowest test_rmse
    ├── promote_production.py   moves the production alias, archives the old version
    └── drift_check.py          Evidently drift report
```

## Decisions

Why the project is built the way it is.

### Experiment tracking

`src/train.py` uses MLflow autologging (`mlflow.sklearn.autolog()`) and adds one
metric by hand, `test_rmse`.

**Why autolog is not enough on its own.** Autolog records the model's settings,
its scores and the trained model automatically. The scores it records, such as
`training_root_mean_squared_error`, are measured on the training data, which the
model has already seen. They look much better than real performance. In one test
run the training RMSE was about 0.22 while the test RMSE was about 0.53.

**What is logged by hand.** `test_rmse` is the RMSE on the held-out test set
(20% of the data, never used for training). It is the honest measure of how the
model performs on new data, so it is the number to compare runs by.

**Why the name is `test_rmse`.** MLflow shows autolog's training metrics next to
ours. Using a clear name, and not just `rmse`, makes it obvious which one is
which. When comparing runs in the MLflow UI, sort and compare by `test_rmse`, and
ignore the `training_*` metrics.

**Units.** The dataset's prices are in units of $100,000, so an RMSE of 0.5 means
a typical error of about $50,000.

**Checkpointing.** There is no checkpointing in `train.py`, on purpose. Training
takes seconds, so a failed run is simply re-run. Every successful run's model is
stored in the MLflow registry, which acts as the history of saved models. For
long-running training, I would save a checkpoint every few epochs.

### Model registry and promotion

**Every run is registered.** `train.py` passes `registered_model_name` to autolog,
so each run adds a new version of `housing-price-model` to the MLflow registry.
The registry is therefore a full history of candidate models.

**Staging is set by a script.** `src/promote_staging.py` reads the `test_rmse` of
every registered version, finds the lowest, and points the `staging` alias at it.
Run it after a batch of training runs.

**Production is deliberately not set automatically.** The `production` alias is
only ever set by a person, who runs a command and chooses the version. This was a
conscious choice:

- A lower `test_rmse` on one test split does not guarantee a better model in
  practice, so a human should look at the runs before anything goes live.
- If promotion were automatic, a bad run could replace a good model with no one
  noticing.
- Serving loads `models:/housing-price-model@production`, so the alias is the
  switch that decides what is live. Keeping that switch manual keeps the decision
  with a person.

In short, the script recommends a model (`staging`), and a person approves it
(`production`).

**Promoting and rolling back.** `src/promote_production.py` takes the version number to put
into production (`--version N`, as in Getting started). Only a version that is in `staging`, or one tagged `archived` (a rollback), can be
promoted. Any other version is refused, so nothing skips the staging step. The
script then moves the `production` alias to that version (a version promoted from
`staging` loses its `staging` alias, so it holds only one), and tags the version it replaced with `status=archived`. Tags stay on a version, so the registry keeps a record of every version that was ever archived. If an archived version is promoted again, its tag is cleared. There is deliberately no `archived` alias, because an alias can point at only one version and would only remember the latest.

To roll back, run the script again with the number of an archived version. The API
reads the alias once at startup, so restart it after a promotion:

    docker compose restart fast-api

### Feature store

Not used. For training and testing, the 8 housing features are
already calculated and stored as plain columns in a fixed table (for example,
`AveRooms` is already total rooms divided by households), so there is nothing to
compute or keep in sync. For inference, the caller sends all 8 values in each
request, so the API has nothing to look up.
