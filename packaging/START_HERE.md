# Harm Severity Grader: setup guide

This folder holds the analyst app and the harm-severity model from our capstone
project. The app runs entirely on your own computer. It does not upload any
reports anywhere. The only things it downloads are software packages and a
public text model on the first run.

Build: {{VERSION}}

**What's included:** all source code, the web app, the documentation and
{{MODEL_NOTE}}

**What's not included:** no dataset and no reports. The app starts empty, and
you load reports into it yourself (see "Putting reports in the app" below).

---

## What you need

| | |
|---|---|
| Python | 3.11 recommended (3.10 or 3.12 also work). 3.13 is **not** supported yet. |
| Node.js | 18 or newer (used once, to build the web pages). |
| Disk space | About 6 GB for the Python packages and models. |
| Internet | Needed for the first run only. |
| Time | The first run takes 5–10 minutes. Later starts take seconds. |

---

## macOS

1. Install the tools. With [Homebrew](https://brew.sh):
   ```bash
   brew install python@3.11 node
   ```
   (Or use the installers from python.org and nodejs.org.)
2. Unzip this folder, open **Terminal**, and go into it:
   ```bash
   cd ~/Downloads/3-bucket-grader     # wherever you unzipped it
   ```
3. Start the app:
   ```bash
   ./start_app.sh
   ```
4. Open **http://127.0.0.1:8000** in your browser.

If macOS says permission is denied, run `chmod +x start_app.sh analyst_app/*.sh`
once and try again.

---

## Linux (Ubuntu / Debian)

1. Install Python:
   ```bash
   sudo apt update
   sudo apt install python3.11 python3.11-venv    # Ubuntu 22.04
   # Ubuntu 24.04 already has 3.12: sudo apt install python3.12-venv
   ```
2. Install Node.js 18 or newer. The `nodejs` package from apt is often too old.
   Use [nodejs.org](https://nodejs.org) or nvm:
   ```bash
   curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
   # close and reopen the terminal, then:
   nvm install 20
   ```
3. Unzip this folder and start the app:
   ```bash
   unzip 3-bucket-grader-*.zip
   cd 3-bucket-grader
   ./start_app.sh
   ```
4. Open **http://127.0.0.1:8000** in your browser.

---

## Windows (via WSL)

The start script is written for Linux and macOS. On Windows it runs inside
**WSL** (Windows Subsystem for Linux), which Microsoft provides for free.

1. Install WSL once. Open **PowerShell as Administrator** and run:
   ```powershell
   wsl --install
   ```
   Restart when it asks. Ubuntu then opens and asks you to pick a username and
   password.
2. In the Ubuntu window, install the tools:
   ```bash
   sudo apt update
   sudo apt install -y unzip python3.12-venv
   curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
   # close and reopen Ubuntu, then:
   nvm install 20
   ```
3. Copy the zip into Ubuntu and unzip it. Your Windows Downloads folder is at
   `/mnt/c/Users/<your Windows name>/Downloads`:
   ```bash
   cp /mnt/c/Users/<your Windows name>/Downloads/3-bucket-grader-*.zip ~
   cd ~
   unzip 3-bucket-grader-*.zip
   cd 3-bucket-grader
   ./start_app.sh
   ```
   Unzipping inside the Ubuntu home folder (`~`) instead of under `/mnt/c` makes
   the first run several times faster.
4. Open **http://127.0.0.1:8000** in your normal Windows browser (Edge, Chrome).

---

## Using the app

- **Stop:** press `Ctrl-C` in the terminal.
- **Start again later:** `./start_app.sh` from the same folder. Your uploaded
  reports and review decisions are kept in `analyst_app/local_state/`.
- **Guide:** the app's **Guide** page walks through each screen.

### Putting reports in the app

The app starts with no reports. You can fill it in two ways.

**A MIDAS export.** On the **Overview** page, click **Upload MIDAS export** and
choose an Excel `.xlsx` file with the usual MIDAS column names. The
`event_comments` column (the narrative) is required. The app reads only the
intake fields (narrative, location, service, age, medications) and ignores the
review-time fields. Upload exports oldest first so that "similar reports" and
"new kind of event" have history to compare against.

**The synthetic sample dataset.** If you have the synthetic MIDAS dataset file
we used in the project, put it here:
```
3-bucket-grader/data/LOCAL_ONLY_student_facing_candidate.parquet
```
Then start with:
```bash
./start_app.sh --demo
```
This loads 1,300 sample reports (August to October 2024) so that every page has
something to show. Loading takes about 5 minutes and happens only once.

### Event types

The event-type column shows as "unavailable" in this package. That model lives
in a separate repository (`11-buckets`). Everything else works without it.

---

## If something goes wrong

| Message | What to do |
|---|---|
| `Install Python 3.11 ...` | Python 3.10–3.12 isn't installed or isn't on your PATH. Install it as above, then run the script again. |
| `Install Node.js 18 or newer` | Install Node as above. Check the version with `node --version`. |
| `Put the dataset at data/...` | This package doesn't include the trained model, so the app has to train it from the dataset. Add the dataset file (see above), or ask us for a package that includes the model. |
| `address already in use` | Another copy of the app is already running. Close it, or close the other program that uses port 8000. |
| The first run stopped partway | Run `./start_app.sh` again. It starts the setup over. |
| `No space left on device` during setup | PyTorch needs a few GB of temporary space. Some Linux systems keep `/tmp` in memory. Run `mkdir -p ~/piptmp && TMPDIR=~/piptmp ./start_app.sh` instead. |

To start over from scratch, delete `.venv`, `analyst_app/local_state` and
`analyst_app/frontend/node_modules`.

More detail: `README.md` (the model and its results), `PROJECT_GUIDE.md`
(project overview), `DEPLOYMENT.md` (hosting and HIPAA) and
`SPONSOR_CONTAINER.md` (grading your own labelled reports offline with Docker).
