# project-mlops-local

## Experiment tracking decisions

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

## Model registry and promotion decisions

**Every run is registered.** `train.py` passes `registered_model_name` to autolog,
so each run adds a new version of `RandomForestRegressor` to the MLflow registry.
The registry is therefore a full history of candidate models.

**Staging is set by a script.** `src/register_alias.py` reads the `test_rmse` of
every registered version, finds the lowest, and points the `staging` alias at it.
Run it after a batch of training runs:

    uv run python src/register_alias.py

**Production is deliberately not set automatically.** The `production` alias is
only ever set by a person, in the MLflow UI. This was a conscious choice:

- A lower `test_rmse` on one test split does not guarantee a better model in
  practice, so a human should look at the runs before anything goes live.
- If promotion were automatic, a bad run could replace a good model with no one
  noticing.
- Serving loads `models:/RandomForestRegressor@production`, so the alias is the
  switch that decides what is live. Keeping that switch manual keeps the decision
  with a person.

In short, the script recommends a model (`staging`), and a person approves it
(`production`).
