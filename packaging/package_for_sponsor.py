#!/usr/bin/env python3
"""Build a zip of this project to send to the sponsor.

    python3 packaging/package_for_sponsor.py                  # -> release/3-bucket-grader-<date>-<commit>.zip
    python3 packaging/package_for_sponsor.py --without-model  # ship without the trained model
    python3 packaging/package_for_sponsor.py -o somewhere.zip

What goes in:
  - every file tracked by git, as it is in the working tree;
  - the trained severity model (severity_model/{vectorizer,model,calibrator}.joblib),
    which git ignores. Run `python3 severity_model.py` first to create it. Without
    it the sponsor would need the dataset to train the model before the app can start;
  - packaging/START_HERE.md at the top of the zip (setup for Linux, macOS, Windows).

What never goes in: data files (parquet, csv, xlsx, sqlite, ...), anything named
LOCAL_ONLY*, the data/ folders, local app state, virtualenvs, node_modules.
The finished zip is checked again against these rules before the script reports success.
"""

import argparse
import datetime as dt
import fnmatch
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP = "3-bucket-grader"  # folder name inside the zip

MODEL_FILES = [f"severity_model/{n}.joblib" for n in ("vectorizer", "model", "calibrator")]

# Anything matching these is data (or derived from it) and is never shipped.
DATA_PATTERNS = [
    "*.parquet", "*.csv", "*.tsv", "*.xlsx", "*.xls", "*.jsonl", "*.ndjson",
    "*.sqlite", "*.sqlite3", "*.sqlite-*", "*.sqlite3-*", "*.db",
    "*.npy", "*.npz", "*LOCAL_ONLY*",
    "data/*", "analyst_app/data/*", "*/local_state/*", "local_state/*",
    "*/demo_exports/*", "*/tutorial_exports/*",
    ".env", ".env.*", "*/.env", "*/.env.*",  # sign-in secrets
]
# Tracked files that match a data pattern but hold no report data.
ALLOWED = {
    "data/README.md",
    "analyst_app/data/README.md",
    "analyst_app/evaluation/similar_reports_labels.csv",  # synthetic report IDs and 0/1 labels only
}
# Tracked, but only useful to us, not to the sponsor.
SKIP_PREFIXES = ("packaging/",)


def is_data(path: str) -> bool:
    if path in ALLOWED:
        return False
    return any(fnmatch.fnmatch(path, p) for p in DATA_PATTERNS)


def add_text(zf: zipfile.ZipFile, name: str, text: str) -> None:
    info = zipfile.ZipInfo(name, dt.datetime.now().timetuple()[:6])
    info.external_attr = 0o100644 << 16  # regular file, readable by everyone
    info.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(info, text)


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"git {' '.join(args)} failed ({exc}). Run this from a git checkout of the project.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, help="zip file to write (default: release/...)")
    parser.add_argument("--without-model", action="store_true",
                        help="package even though the trained severity model is missing or unwanted")
    args = parser.parse_args()

    commit = git("rev-parse", "--short", "HEAD").strip()
    today = dt.date.today().isoformat()
    dirty = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
    if dirty:
        print(f"Note: {len(dirty)} tracked file(s) have uncommitted changes; packaging them as they are now:")
        for path in dirty:
            print(f"  {path}")

    tracked = [p for p in git("ls-files", "-z").split("\0") if p]
    files, excluded = [], []
    for path in tracked:
        if path.startswith(SKIP_PREFIXES):
            continue
        if is_data(path):
            excluded.append(path)
        elif (ROOT / path).is_file():
            files.append(path)

    # The trained model (gitignored, so add it explicitly).
    missing = [m for m in MODEL_FILES if not (ROOT / m).is_file()]
    if args.without_model:
        include_model = False
    elif missing:
        sys.exit(
            "The trained severity model is missing: " + ", ".join(missing) + "\n"
            "Without it the sponsor needs the dataset before the app will start.\n"
            "Create it with `python3 severity_model.py` (needs the dataset in data/), "
            "or rerun with --without-model."
        )
    else:
        include_model = True
        files += MODEL_FILES

    if include_model:
        stamp = dt.datetime.fromtimestamp((ROOT / "severity_model/model.joblib").stat().st_mtime)
        model_note = (f"the trained severity model (built {stamp:%Y-%m-%d}), so the app starts "
                      "without the dataset.")
    else:
        model_note = ("**not** the trained severity model. The first start needs the dataset in "
                      "`data/` to train it (see \"Putting reports in the app\").")
    version = f"commit `{commit}`, packaged {today}"
    readme = (ROOT / "packaging/START_HERE.md").read_text()
    readme = readme.replace("{{VERSION}}", version).replace("{{MODEL_NOTE}}", model_note)

    out = args.output or ROOT / "release" / f"{TOP}-{today.replace('-', '')}-{commit}.zip"
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(files):
            # from_file keeps the executable bit, so ./start_app.sh works after unzip.
            info = zipfile.ZipInfo.from_file(ROOT / path, f"{TOP}/{path}")
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, (ROOT / path).read_bytes())
        add_text(zf, f"{TOP}/START_HERE.md", readme)
        add_text(zf, f"{TOP}/data/README.md",
                 "Location for the synthetic dataset (not included):\n"
                 "LOCAL_ONLY_student_facing_candidate.parquet\n"
                 "Then run ./start_app.sh --demo (see START_HERE.md).\n")

    # Check the finished zip against the data rules, independently of the selection above.
    with zipfile.ZipFile(out) as zf:
        names = [n[len(TOP) + 1:] for n in zf.namelist()]
        leaked = [n for n in names if is_data(n)]
        if not include_model:
            leaked += [n for n in names if n.endswith(".joblib")]
    if leaked:
        out.unlink()
        sys.exit("Stopped: these data files ended up in the zip, so it was deleted:\n  " + "\n  ".join(leaked))

    size_mb = out.stat().st_size / 1e6
    print(f"\nWrote {out}  ({len(names)} files, {size_mb:.1f} MB)")
    print(f"Trained model included: {'yes' if include_model else 'NO'}")
    if excluded:
        print(f"Left out {len(excluded)} tracked data file(s): {', '.join(excluded)}")
    print("Setup guide inside the zip: START_HERE.md")


if __name__ == "__main__":
    main()
