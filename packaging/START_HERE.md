# Harm Severity Grader: setup guide

This folder holds the analyst app and the harm-severity model. The app runs
entirely on the local computer and does not upload reports anywhere. The only
downloads are software packages and a public text model, on the first run.

Build: {{VERSION}}

**Included:** all source code, the web app, the documentation and
{{MODEL_NOTE}}

**Not included:** any dataset or reports. The app starts empty; see "Loading
reports" below.

---

## Requirements

| | |
|---|---|
| Python | 3.11 recommended (3.10 and 3.12 also work). 3.13 is **not** supported. |
| Node.js | 18 or newer (used once, to build the web pages). |
| Disk space | About 6 GB for the Python packages and models. |
| Internet | Needed for the first run only. |
| Time | The first run takes 5–10 minutes; later starts take seconds. |

---

## macOS

1. Install the tools. With [Homebrew](https://brew.sh):
   ```bash
   brew install python@3.11 node
   ```
   The installers from python.org and nodejs.org also work.
2. Unzip the package, open **Terminal**, and change into the folder:
   ```bash
   cd ~/Downloads/3-bucket-grader     # or wherever it was unzipped
   ```
3. Start the app:
   ```bash
   ./start_app.sh
   ```
4. Open **http://127.0.0.1:8000** in a browser.

If macOS reports "permission denied", run
`chmod +x start_app.sh analyst_app/*.sh` once and try again.

---

## Linux (Ubuntu / Debian)

1. Install Python:
   ```bash
   sudo apt update
   sudo apt install python3.11 python3.11-venv    # Ubuntu 22.04
   # Ubuntu 24.04 ships 3.12: sudo apt install python3.12-venv
   ```
2. Install Node.js 18 or newer. The `nodejs` package from apt is often too
   old; use [nodejs.org](https://nodejs.org) or nvm:
   ```bash
   curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
   # close and reopen the terminal, then:
   nvm install 20
   ```
3. Unzip the package and start the app:
   ```bash
   unzip 3-bucket-grader-*.zip
   cd 3-bucket-grader
   ./start_app.sh
   ```
4. Open **http://127.0.0.1:8000** in a browser.

---

## Windows (via WSL)

The start script is written for Linux and macOS. On Windows it runs inside
**WSL** (Windows Subsystem for Linux), a free part of Windows.

1. Install WSL once: open **PowerShell as Administrator** and run
   ```powershell
   wsl --install
   ```
   Restart when prompted. Ubuntu then opens and asks for a new username and
   password.
2. In the Ubuntu window, install the tools:
   ```bash
   sudo apt update
   sudo apt install -y unzip python3.12-venv
   curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
   # close and reopen Ubuntu, then:
   nvm install 20
   ```
3. Copy the zip into Ubuntu and unzip it. The Windows Downloads folder is at
   `/mnt/c/Users/<Windows user name>/Downloads`:
   ```bash
   cp /mnt/c/Users/<Windows user name>/Downloads/3-bucket-grader-*.zip ~
   cd ~
   unzip 3-bucket-grader-*.zip
   cd 3-bucket-grader
   ./start_app.sh
   ```
   Unzipping in the Ubuntu home folder (`~`) rather than under `/mnt/c` makes
   the first run several times faster.
4. Open **http://127.0.0.1:8000** in a Windows browser (Edge, Chrome).

---

## Using the app

- **Stop:** press `Ctrl-C` in the terminal.
- **Start again:** run `./start_app.sh` from the same folder. Uploaded reports
  and review decisions are kept in `analyst_app/local_state/`.
- **Guide:** the app's **Guide** page walks through each screen.
- **Sign-in with Microsoft** is off by default; `SIGN_IN.md` explains how to
  turn it on.

### Loading reports

The app starts with no reports. There are two ways to fill it.

**A MIDAS export.** On the **Overview** page, click **Upload MIDAS export** and
choose an Excel `.xlsx` file with the usual MIDAS column names (at most 500
reports per file). `Event No.`, `Event Date` and `Event Comments` are
required. The app reads only intake fields (narrative, location, service,
age, medications) and ignores review-time fields. Uploading exports oldest
first gives "similar reports" and "new kind of event" history to compare
against.

**The synthetic sample dataset.** With a copy of the project's synthetic MIDAS
dataset, place it at
```
3-bucket-grader/data/LOCAL_ONLY_student_facing_candidate.parquet
```
and start with
```bash
./start_app.sh --demo
```
This loads 1,300 sample reports (August to October 2024) so every page has
something to show. Loading takes about 5 minutes and happens once.

### Event types

The event-type column shows as "unavailable" in this package. That model is
in a separate repository (`11-buckets`); the main `README.md` explains how to
add it. Everything else works without it.

---

## Troubleshooting

| Message | Fix |
|---|---|
| `Install Python 3.11 ...` | Python 3.10–3.12 is not installed or not on the PATH. Install it as above and run the script again. |
| `Install Node.js 18 or newer` | Install Node as above; `node --version` shows the version. |
| `Put the dataset at data/...` | This package does not include the trained model, so the app has to train it from the dataset. Add the dataset file (see above), or use a package built with the model. |
| `address already in use` | Another copy of the app, or another program, is using port 8000. Close it. |
| The first run stopped partway | Run `./start_app.sh` again; it repeats the setup. |
| `No space left on device` during setup | PyTorch needs a few GB of temporary space, and some Linux systems keep `/tmp` in memory. Run `mkdir -p ~/piptmp && TMPDIR=~/piptmp ./start_app.sh` instead. |

To start over from scratch, delete `.venv`, `analyst_app/local_state` and
`analyst_app/frontend/node_modules`.

## Further documentation

- `README.md`: overview, the app's pages, the model and its results, limitations
- `analyst_app/README.md`: how the app works, configuration, API
- `PIPELINE.md`: model design and every experiment
- `DEPLOYMENT.md`: hosting with real reports (PHI, HIPAA)
- `SIGN_IN.md`: sign-in with Microsoft and the audit log
- `EVALUATION_CONTAINER.md`: scoring the model on real labelled reports offline, with Docker
- `CONTRIBUTING.md`: development setup, tests and project rules
