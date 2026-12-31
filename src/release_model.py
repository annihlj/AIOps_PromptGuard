"""Register a packaged model version and move the aliases (release process, see README).

Run from the project folder (venv active, .env filled in):
    python src/release_model.py status                                  # versions, aliases, criteria
    python src/release_model.py register --run-id <packaging run id>    # new version + alias "challenger"
    python src/release_model.py promote --version 2 --yes               # alias "champion" -> version 2
    python src/release_model.py promote --version 1 --yes               # roll back = the same command

"register" never touches "champion". "promote" only runs with --yes: moving champion changes the model of
everything that loads models:/promptguard@champion (API, Streamlit app, online demo after a restart), so it
is done only after the group has agreed. The previous champion version is written as a tag on the new one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from predict import ALIAS, REGISTERED_MODEL, Predictor  # noqa: E402

CHALLENGER = "challenger"
# run tags copied to the model version, so they are visible in the registry
COPIED_TAGS = ["source_run_id", "model_variant", "runtime", "inference_quantization", "policy_version",
               "packaging_git_commit", "own_prompts_check", "release_criteria"]


def logged_model_uri(client: mlflow.MlflowClient, run_id: str) -> str:
    run = client.get_run(run_id)
    models = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id],
                                         filter_string=f"source_run_id = '{run_id}'", output_format="list")
    if len(models) != 1:
        raise SystemExit(f"Expected one logged model in run {run_id}, found {len(models)}.")
    return models[0].model_uri


def status(client: mlflow.MlflowClient) -> None:
    versions = sorted(client.search_model_versions(f"name = '{REGISTERED_MODEL}'"), key=lambda v: int(v.version))
    for v in versions:
        full = client.get_model_version(REGISTERED_MODEL, v.version)        # search does not return aliases
        aliases = ", ".join(full.aliases) or "-"
        print(f"version {v.version}: aliases [{aliases}], run {v.run_id}, "
              f"runtime {full.tags.get('runtime', 'torch')}, release_criteria {full.tags.get('release_criteria', '-')}")


def register(client: mlflow.MlflowClient, run_id: str, description: str | None) -> None:
    run = client.get_run(run_id)
    if not run.data.tags.get("own_prompts_check", "").startswith("passed"):
        raise SystemExit("The packaging check has not passed yet: python src/verify_pyfunc_model.py --run-id "
                         f"{run_id} --log")
    version = mlflow.register_model(logged_model_uri(client, run_id), REGISTERED_MODEL)
    for key in COPIED_TAGS:
        if key in run.data.tags:
            client.set_model_version_tag(REGISTERED_MODEL, version.version, key, run.data.tags[key])
    if description:
        client.update_model_version(REGISTERED_MODEL, version.version, description=description)
    client.set_registered_model_alias(REGISTERED_MODEL, CHALLENGER, version.version)
    print(f"Registered {REGISTERED_MODEL} version {version.version} with alias '{CHALLENGER}'. "
          f"'{ALIAS}' is unchanged.")


def promote(client: mlflow.MlflowClient, version: str, yes: bool) -> None:
    current = client.get_model_version_by_alias(REGISTERED_MODEL, ALIAS).version
    if current == version:
        raise SystemExit(f"'{ALIAS}' already points to version {version}.")
    client.get_model_version(REGISTERED_MODEL, version)                     # fails if it does not exist
    if not yes:
        raise SystemExit(f"'{ALIAS}' would move from version {current} to {version}. "
                         "Only after the group agreed: run again with --yes.")
    client.set_registered_model_alias(REGISTERED_MODEL, ALIAS, version)
    client.set_model_version_tag(REGISTERED_MODEL, version, "previous_champion", current)
    print(f"'{ALIAS}' now points to version {version} (before: {current}). Restart the API, the app and the "
          "online demo (Hugging Face Space) so they load it. Roll back: promote --version "
          f"{current} --yes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="list versions and aliases")
    p_reg = sub.add_parser("register", help="register a packaging run as a new version (alias challenger)")
    p_reg.add_argument("--run-id", required=True)
    p_reg.add_argument("--description", help="text shown at the version in MLflow")
    p_pro = sub.add_parser("promote", help="move the alias champion to a version")
    p_pro.add_argument("--version", required=True)
    p_pro.add_argument("--yes", action="store_true", help="really move champion (after the group agreed)")
    args = parser.parse_args()

    Predictor.connect()
    client = mlflow.MlflowClient()
    if args.command == "status":
        status(client)
    elif args.command == "register":
        register(client, args.run_id, args.description)
    else:
        promote(client, args.version, args.yes)


if __name__ == "__main__":
    main()
