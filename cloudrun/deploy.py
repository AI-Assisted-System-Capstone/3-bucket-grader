"""Publish the hosted demo to Google Cloud Run.

Needs the gcloud CLI, logged in (`gcloud auth login`) with a project that has
billing on (`gcloud config set project <id>`). Creates, in that project:

  - a private Cloud Storage bucket with the graded database, models and
    tutorial exports (mounted read-only into the service; never public);
  - a Secret Manager secret with the shared password;
  - a container image, built by Cloud Build (no local Docker needed);
  - a service account that can read only that bucket and that secret;
  - the Cloud Run service: one instance at most (the app keeps its data in one
    SQLite file), scaled to zero when idle.

    python3 cloudrun/deploy.py --database analyst_app/local_state/hosted.sqlite3 \\
        --tutorial-dir analyst_app/local_state/tutorial_exports --password '...'

Re-running updates everything in place.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "space"))
from deploy import build_bundle, build_code  # noqa: E402  (same bundle and code as the Space)

SERVICE = "midas-demo"
SECRET = "midas-demo-password"
APIS = ["run.googleapis.com", "cloudbuild.googleapis.com", "artifactregistry.googleapis.com",
        "secretmanager.googleapis.com", "storage.googleapis.com", "iam.googleapis.com"]


def gcloud(*args, capture=False, check=True, input=None):
    cmd = ["gcloud", *args, "--quiet"]
    print("$", " ".join(cmd if "versions" not in args else cmd[:4] + ["..."]), flush=True)
    result = subprocess.run(cmd, check=check, text=True, input=input,
                            capture_output=capture)
    return result.stdout.strip() if capture else result


def retry(*args, tries=12):
    """IAM changes take a minute to propagate; a new service account can 400 at first."""
    for attempt in range(tries):
        if subprocess.run(["gcloud", *args, "--quiet"]).returncode == 0:
            return
        print("  not ready yet; retrying in 10 s", flush=True)
        time.sleep(10)
    sys.exit("gcloud kept failing: " + " ".join(args))


def exists(*args):
    return subprocess.run(["gcloud", *args, "--quiet"], capture_output=True).returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True)
    parser.add_argument("--tutorial-dir")
    parser.add_argument("--password", required=True)
    parser.add_argument("--region", default="us-east4")  # Northern Virginia, closest to Pennsylvania
    parser.add_argument("--skip-data", action="store_true", help="code-only redeploy")
    args = parser.parse_args()

    project = gcloud("config", "get-value", "project", capture=True)
    if not project:
        sys.exit("Set a project first: gcloud config set project <id>")
    bucket = f"gs://{project}-midas-demo-data"
    image = f"{args.region}-docker.pkg.dev/{project}/midas/app"
    account = f"{SERVICE}-run@{project}.iam.gserviceaccount.com"

    gcloud("services", "enable", *APIS)

    if not exists("storage", "buckets", "describe", bucket):
        gcloud("storage", "buckets", "create", bucket, f"--location={args.region}",
               "--uniform-bucket-level-access", "--public-access-prevention")
    if not args.skip_data:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            build_bundle(bundle, args.database, args.tutorial_dir)
            gcloud("storage", "rsync", str(bundle), bucket, "--recursive", "--delete-unmatched-destination-objects")

    if exists("secrets", "describe", SECRET):
        gcloud("secrets", "versions", "add", SECRET, "--data-file=-", input=args.password)
    else:
        gcloud("secrets", "create", SECRET, "--data-file=-", input=args.password)

    if not exists("iam", "service-accounts", "describe", account):
        gcloud("iam", "service-accounts", "create", f"{SERVICE}-run", "--display-name=MIDAS demo (Cloud Run)")
    retry("storage", "buckets", "add-iam-policy-binding", bucket,
           f"--member=serviceAccount:{account}", "--role=roles/storage.objectViewer")
    retry("secrets", "add-iam-policy-binding", SECRET,
           f"--member=serviceAccount:{account}", "--role=roles/secretmanager.secretAccessor")

    if not exists("artifacts", "repositories", "describe", "midas", f"--location={args.region}"):
        gcloud("artifacts", "repositories", "create", "midas", "--repository-format=docker",
               f"--location={args.region}")
    with tempfile.TemporaryDirectory() as tmp:
        code = Path(tmp) / "code"
        build_code(code)
        (code / "Dockerfile").write_text((REPO / "cloudrun" / "Dockerfile").read_text())
        (code / "cloudrun").mkdir()
        (code / "cloudrun" / "start.sh").write_text((REPO / "cloudrun" / "start.sh").read_text())
        gcloud("builds", "submit", str(code), f"--tag={image}", f"--region={args.region}", "--timeout=3600")

    deploy = [
        "run", "deploy", SERVICE, f"--image={image}", f"--region={args.region}",
        f"--service-account={account}", "--execution-environment=gen2",
        "--cpu=4", "--memory=16Gi", "--min-instances=0", "--max-instances=1",
        # Uploads are graded after the response is sent, so keep CPU on while
        # the instance is up; it still scales to zero when idle.
        "--no-cpu-throttling", "--cpu-boost", "--timeout=900", "--concurrency=20",
        # Loading three models from the mounted bucket takes a minute or two.
        "--startup-probe=tcpSocket.port=8080,periodSeconds=10,timeoutSeconds=5,failureThreshold=30",
        "--allow-unauthenticated",  # the app asks for the shared password itself
        f"--add-volume=name=bundle,type=cloud-storage,bucket={bucket[5:]},readonly=true",
        "--add-volume-mount=volume=bundle,mount-path=/bundle",
        f"--set-secrets=MIDAS_ACCESS_PASSWORD={SECRET}:latest",
    ]
    gcloud(*deploy)
    url = gcloud("run", "services", "describe", SERVICE, f"--region={args.region}",
                 "--format=value(status.url)", capture=True)
    # Cloud Run answers on two addresses; accept both (^;^ keeps the comma).
    urls = json.loads(gcloud("run", "services", "describe", SERVICE, f"--region={args.region}",
                             "--format=json(metadata.annotations,status.url)", capture=True))
    extra = json.loads(urls.get("metadata", {}).get("annotations", {}).get("run.googleapis.com/urls", "[]"))
    hosts = sorted({u.split("://", 1)[-1] for u in [url, *extra]})
    gcloud("run", "services", "update", SERVICE, f"--region={args.region}",
           f"--update-env-vars=^;^MIDAS_PUBLIC_HOST={','.join(hosts)}")
    print(json.dumps({"url": url, "bucket": bucket, "region": args.region}, indent=2))
    print(f"Share {url} and the password.")


if __name__ == "__main__":
    main()
