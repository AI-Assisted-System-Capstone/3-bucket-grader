"""Publish the hosted demo to Hugging Face.

Two repos under your account:
  <user>/midas-demo-data   private dataset: graded database, models, tutorial exports
  <user>/midas-demo        public Docker Space: the code (already public on GitHub)

The Space downloads the private dataset at startup with a token stored as a
Space secret, and the site asks for a shared password. Needs `huggingface-cli
login` with a write token first.

    python3 space/deploy.py --database analyst_app/local_state/hosted.sqlite3 \\
        --tutorial-dir analyst_app/local_state/tutorial_exports --password '...'
"""

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, get_token

REPO = Path(__file__).resolve().parents[1]
EVENT_TYPE = REPO.parent / "11-buckets"
CODE = [
    "data_pipeline.py", "severity_model.py", "distilbert_model.py",
    "analyst_app/backend", "analyst_app/requirements.txt",
    "analyst_app/frontend/package.json", "analyst_app/frontend/package-lock.json",
    "analyst_app/frontend/index.html", "analyst_app/frontend/src", "analyst_app/frontend/vite.config.ts",
    "analyst_app/frontend/tsconfig.json", "space/requirements.txt", "space/start.sh",
]


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules"))
    else:
        shutil.copy2(src, dst)


def build_bundle(folder, database, tutorial_dir):
    copy(Path(database), folder / "hosted.sqlite3")
    for name in ("vectorizer.joblib", "model.joblib", "calibrator.joblib", "config.json"):
        copy(REPO / "severity_model" / name, folder / "severity_model" / name)
    bert = REPO / "distilbert_output" / "grade_len256" / "final"
    for part in ("config.json", "calibrator.joblib", "model", "tokenizer"):
        copy(bert / part, folder / "distilbert" / part)
    for part in ("src/pipeline.py", "src/mtl.py", "outputs/baseline/model_seed0.pt",
                 "outputs/baseline/train_log_seed0.json"):
        copy(EVENT_TYPE / part, folder / "event_type" / part)
    if tutorial_dir:
        for f in Path(tutorial_dir).glob("*.xlsx"):
            copy(f, folder / "tutorial_exports" / f.name)


def build_code(folder):
    for item in CODE:
        if (REPO / item).exists():
            copy(REPO / item, folder / item)
    copy(REPO / "space" / "Dockerfile", folder / "Dockerfile")
    copy(REPO / "space" / "README.md", folder / "README.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True)
    parser.add_argument("--tutorial-dir")
    parser.add_argument("--password", required=True, help="the shared password visitors type")
    parser.add_argument("--space", default="midas-demo")
    parser.add_argument("--data", default="midas-demo-data")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    space, data = f"{user}/{args.space}", f"{user}/{args.data}"
    api.create_repo(data, repo_type="dataset", private=True, exist_ok=True)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        bundle, code = Path(tmp) / "bundle", Path(tmp) / "code"
        build_bundle(bundle, args.database, args.tutorial_dir)
        print(f"Uploading data and models to the private dataset {data} ...")
        api.upload_folder(repo_id=data, repo_type="dataset", folder_path=bundle,
                          commit_message="Demo workspace and models")
        build_code(code)
        api.add_space_secret(space, "HF_TOKEN", get_token())
        api.add_space_secret(space, "MIDAS_ACCESS_PASSWORD", args.password)
        api.add_space_variable(space, "MIDAS_DATA_REPO", data)
        print(f"Uploading the app to the Space {space} ...")
        api.upload_folder(repo_id=space, repo_type="space", folder_path=code,
                          commit_message="Deploy analyst app")
    host = f"{user}-{args.space}".replace("_", "-").lower()
    print(f"Done. Building now (about 10 minutes): https://huggingface.co/spaces/{space}")
    print(f"Share this link and the password: https://{host}.hf.space")


if __name__ == "__main__":
    main()
