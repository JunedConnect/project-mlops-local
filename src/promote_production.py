import argparse
import os

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True, help="model version to promote to production")
    new = str(parser.parse_args().version)

    load_dotenv()
    mlflow.set_tracking_uri(f"http://localhost:{os.getenv('MLFLOW_PORT')}")
    client = MlflowClient()
    model_name = "housing-price-model"

    # Which version is in production now? None if there isn't one yet.
    try:
        old = str(client.get_model_version_by_alias(model_name, "production").version)
    except MlflowException:
        old = None

    if old == new:
        raise SystemExit(f"Version {new} is already in production")

    # Only two kinds of version may go live: the one in staging, or an archived one (a rollback).
    try:
        is_archived = client.get_model_version(model_name, new).tags.get("status") == "archived"
    except MlflowException:
        raise SystemExit(f"Version {new} of {model_name} does not exist")
    try:
        staging = str(client.get_model_version_by_alias(model_name, "staging").version)
    except MlflowException:
        staging = None
    if new != staging and not is_archived:
        raise SystemExit(f"Version {new} is not in staging or archived, so it cannot go to production. Staging is version {staging}")

    # Move the alias first. If the new version doesn't exist this fails and nothing has changed.
    client.set_registered_model_alias(model_name, "production", new)

    # If the new version has the staging alias, clear the alias (as it is no longer in staging).
    if new == staging:
        client.delete_registered_model_alias(model_name, "staging")

    # If the new version was archived earlier,and then was moved to live again (i.e. a rollback), clear the tag.
    client.delete_model_version_tag(model_name, new, "status")

    # The alias says what is live. The tag is only a record of what was replaced.
    if old:
        client.set_model_version_tag(model_name, old, "status", "archived")

    print(f"Version {new} is now production" + (f", version {old} archived" if old else ""))
    print("Restart the API: docker compose restart fast-api")


if __name__ == "__main__":
    main()
