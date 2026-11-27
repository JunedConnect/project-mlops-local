import os

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient


def main():
    # Connect to the same MLflow server that train.py logs to.
    load_dotenv()
    mlflow.set_tracking_uri(f"http://localhost:{os.getenv('MLFLOW_PORT')}")
    client = MlflowClient()

    model_name = "housing-price-model"
    alias = "staging"

    # 1. Get every registered version of the model.
    versions = client.search_model_versions(f"name='{model_name}'")

    # 2. Look up the test_rmse of the run that each version came from.
    scores = {}
    for version in versions:
        run = client.get_run(version.run_id)
        test_rmse = run.data.metrics.get("test_rmse")
        if test_rmse is None:
            print(f"Skipping version {version.version}: its run has no test_rmse")
        else:
            scores[version.version] = test_rmse

    if len(scores) == 0:
        raise ValueError(f"No versions of {model_name} have a test_rmse to compare")

    # 3. Print them all, lowest (best) first.
    print(f"{'version':>8}  {'test_rmse':>10}")
    for version_number, test_rmse in sorted(scores.items(), key=lambda item: item[1]):
        print(f"{version_number:>8}  {test_rmse:>10.4f}")

    # 4. The best version is the one with the lowest test_rmse.
    best_version = min(scores, key=scores.get)

    # 5. Point the staging alias at it. If another version had it, it moves.
    client.set_registered_model_alias(model_name, alias, best_version)
    print(f"\nAlias '{alias}' now points to version {best_version} "
          f"(test_rmse {scores[best_version]:.4f})")
    print("The 'production' alias was not touched. Promote with promote_production.py --version N")


if __name__ == "__main__":
    main()
