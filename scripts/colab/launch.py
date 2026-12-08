"""Run a job file of scripts/kaggle/jobs on a Colab VM through the Colab command-line client (`colab`).

The job format is that of scripts/kaggle/launch.py; the VM runs the same scripts/kaggle/kernel.py.

Storage is the Google Drive of the Colab account, under `abstraction/`:
  inputs/<source>/...   the job's inputs, copied once from the local outputs of the Kaggle sources
                        (`stage` copies them into the locally synced Drive folder; Drive for desktop uploads them)
  jobs/<slug>/          the job's working folder (job.json, logs/, runs/, console.log, exit_code), copied from the
                        VM to Drive every SYNC_MINUTES and at the end; a job pushed again restores it first, so
                        finished commands are skipped and trainers resume from their checkpoints (see kernel.py)

Without a Drive mount (`--upload`) the inputs are uploaded in 20 MB parts instead, the VM writes a snapshot of the
working folder (without images/) every SYNC_MINUTES, and `watch` downloads it every PULL_MINUTES into the same
jobs/<slug>/ of the local Drive folder; a job pushed again uploads that copy first, so it also resumes.

Mounting Drive on a new VM opens a Google consent page in the browser; it has to be accepted within
--consent-wait seconds.

Local paths: --data (default: the main checkout, which holds runs/kaggle/<slug> and datasets/) and --drive (the
synced Drive folder, default COLAB_DRIVE or H:/My Drive/abstraction).

Usage:
  python scripts/colab/launch.py stage  scripts/kaggle/jobs/<job>.yaml
  python scripts/colab/launch.py push   scripts/kaggle/jobs/<job>.yaml --gpu T4 [--session NAME] [--upload]
  python scripts/colab/launch.py watch  scripts/kaggle/jobs/<job>.yaml   (keeps the kernel busy until the job ends)
  python scripts/colab/launch.py status scripts/kaggle/jobs/<job>.yaml
  python scripts/colab/launch.py fetch  scripts/kaggle/jobs/<job>.yaml   (output to runs/colab/<slug>/)
  python scripts/colab/launch.py stop   scripts/kaggle/jobs/<job>.yaml
"""
import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "kaggle"))
from launch import REPOSITORY, git, slug_of  # noqa: E402

from abstraction.utils.config import REPO_ROOT  # noqa: E402

KERNEL = Path(__file__).parents[1] / "kaggle" / "kernel.py"
COLAB = os.environ.get("COLAB_CLI", "colab")
VM_DRIVE = "/content/drive/MyDrive/abstraction"
MAIN_CHECKOUT = Path.home() / "Documents" / "GitHub" / "minor"
SYNC_MINUTES = 10
PULL_MINUTES = 30
PART = 20 * 1024 * 1024
MAX_DEPTH = 6
EXCLUDE = ["checkpoint.pt", "*.png", "images"]

WRAPPER = r'''
import json, os, pathlib, subprocess, sys, time
CFG = json.loads(__CFG__)
slug = CFG["slug"]
drive = pathlib.Path(CFG["vm_drive"])
work = pathlib.Path("/content/work") / slug
inp = pathlib.Path("/content/in") / slug
work.mkdir(parents=True, exist_ok=True)
inp.mkdir(parents=True, exist_ok=True)
subprocess.run("command -v rsync >/dev/null || (apt-get -qq update && apt-get -qq install -y rsync)", shell=True)
saved = drive / "jobs" / slug
restore = pathlib.Path("/content/restore_" + slug)
if CFG["mode"] == "upload" and restore.exists() and not (work / "job.json").exists():
    subprocess.run(["rsync", "-a", "--exclude", "exit_code", f"{restore}/", f"{work}/"], check=True)
    print("restored the uploaded copy", flush=True)
store = drive / "inputs" if CFG["mode"] == "drive" else pathlib.Path("/content/inputs")
if CFG["mode"] == "drive":
    if not drive.parent.exists():
        raise SystemExit("Drive is not mounted at " + str(drive.parent))
    saved.mkdir(parents=True, exist_ok=True)
    if (saved / "job.json").exists() and not (work / "job.json").exists():
        subprocess.run(["rsync", "-a", "--exclude", "exit_code", f"{saved}/", f"{work}/"], check=True)
        print("restored", saved, flush=True)
for source in CFG["sources"]:
    link = inp / source
    if not link.exists():
        link.symlink_to(store / source)
if CFG["mode"] == "drive":
    deadline = time.time() + CFG["input_wait"]
    while True:
        missing = [k for k, size in CFG["manifest"].items()
                   if not (inp / k).exists() or (inp / k).stat().st_size != size]
        if not missing:
            break
        if time.time() > deadline:
            raise SystemExit(f"inputs still missing on Drive: {missing[:5]}")
        print(f"waiting for Drive to sync {len(missing)} files, e.g. {missing[0]}", flush=True)
        time.sleep(120)
(work / "exit_code").unlink(missing_ok=True)
job_py = pathlib.Path(f"/content/job_{slug}.py")
job_py.write_text(CFG["source"])
snap = f"/content/snap_{slug}.tar"
sync = (f'rsync -a "{work}/" "{saved}/"' if CFG["mode"] == "drive" else
        f'tar -cf "{snap}.tmp" -C /content/work --exclude images "{slug}" && mv "{snap}.tmp" "{snap}"')
script = pathlib.Path(f"/content/run_{slug}.sh")
script.write_text(f"""
export JOB_INPUT="{inp}" JOB_WORK="{work}" JOB_REPO="/content/repo_{slug}" PYTHONUNBUFFERED=1
python "{job_py}" > "{work}/console.log" 2>&1 &
pid=$!
n=0; while kill -0 $pid 2>/dev/null; do sleep 30; n=$((n+1)); if [ $((n % {CFG["sync_minutes"] * 2})) -eq 0 ]; then {sync}; fi; done
wait $pid; echo $? > "{work}/exit_code"; {sync}
tar -cf "/content/out_{slug}.tar" -C /content/work "{slug}"
""")
subprocess.Popen(["nohup", "bash", str(script)], stdout=open(f"/content/run_{slug}.out", "w"),
                 stderr=subprocess.STDOUT, start_new_session=True)
print("started", slug, flush=True)
'''

WATCH = r'''
import pathlib, subprocess, time
work = pathlib.Path("/content/work") / __SLUG__
last = 0
while not (work / "exit_code").exists():
    time.sleep(30)
    if time.time() - last < 300:
        continue
    last = time.time()
    log = work / "console.log"
    tail = subprocess.run(["tail", "-n", "1", str(log)], capture_output=True, text=True).stdout.strip() if log.exists() else ""
    print(time.strftime("%H:%M"), tail[-200:], flush=True)
print("exit code", (work / "exit_code").read_text().strip(), flush=True)
'''

def colab(*args, stdin=None, check=True, capture=False):
    # an inherited stdin can leave `colab exec` waiting when the launcher runs in the background
    result = subprocess.run([COLAB, *args], input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
                            text=True, capture_output=capture, env={**os.environ, "MSYS_NO_PATHCONV": "1", "PYTHONIOENCODING": "utf-8"})
    if check and result.returncode != 0:
        raise SystemExit(f"colab {' '.join(args[:3])} failed ({result.returncode})"
                         + (f": {result.stderr[-500:]}" if capture else ""))
    return result


def run_python(session, source, timeout=30, capture=False):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(source)
    try:
        return colab("exec", "-s", session, "-f", f.name, "--timeout", str(timeout), capture=capture)
    finally:
        os.unlink(f.name)


def sources_of(job, user):
    """(name on Drive, local folder) of each Kaggle source of the job."""
    out = []
    for kernel in job.get("kernels", []):
        out.append(slug_of(kernel.format(user=user).split("/")[1]))
    for dataset in job.get("datasets", []):
        out.append(slug_of(dataset.split("/")[1]))
    return out


def find_local(name, roots):
    """Shallowest file or directory called `name` under the roots, as (root, path); as kernel.find_input."""
    best = None
    for root in roots:
        for here, dirs, files in os.walk(root):
            depth = len(Path(here).relative_to(root).parts)
            if name in dirs or name in files:
                if best is None or depth < best[0]:
                    best = (depth, root, Path(here) / name)
            if depth >= MAX_DEPTH or (best is not None and depth >= best[0]):
                dirs[:] = []
    if best is None:
        raise SystemExit(f"input {name!r} not found locally under {[str(r) for r in roots]}")
    return best[1], best[2]


def local_sources(job, user, data):
    """Local folder of each source: the fetched Kaggle output runs/kaggle/<slug>, or `colab_local` in the job."""
    folders = {}
    overrides = job.get("colab_local", {})
    for source in sources_of(job, user):
        folder = Path(overrides[source]) if source in overrides else data / "runs" / "kaggle" / source
        if not folder.is_absolute():
            folder = data / folder
        if not folder.exists():
            raise SystemExit(f"source {source}: no local copy at {folder} (fetch it, or set colab_local)")
        folders[source] = folder
    return folders


def excluded(path, patterns):
    return any(fnmatch.fnmatch(part, pattern) for part in path.parts for pattern in patterns)


def plan_inputs(job, user, data):
    """Files to place under inputs/<source>/ so that every input name resolves as on Kaggle: {relative: path}.
    Inside a directory input, files matching `colab_exclude` (default EXCLUDE) are left out; inputs named in
    `colab_keep` keep their checkpoint.pt (a run to resume)."""
    folders = local_sources(job, user, data)
    roots = list(folders.values())
    by_root = {v: k for k, v in folders.items()}
    keep = set(job.get("colab_keep", []))
    files = {}
    for key, name in job.get("inputs", {}).items():
        patterns = [p for p in job.get("colab_exclude", EXCLUDE) if not (key in keep and p == "checkpoint.pt")]
        root, path = find_local(name, roots)
        source = by_root[root]
        members = [path] if path.is_file() else [p for p in path.rglob("*")
                                                 if p.is_file() and not excluded(p.relative_to(path), patterns)]
        for member in members:
            files[f"{source}/{member.relative_to(root).as_posix()}"] = member
    return files


def stage(job, user, data, drive):
    files = plan_inputs(job, user, data)
    copied = 0
    for rel, path in files.items():
        target = drive / "inputs" / rel
        if target.exists() and target.stat().st_size == path.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += path.stat().st_size
    total = sum(p.stat().st_size for p in files.values())
    print(f"staged {len(files)} files ({total / 1e6:.0f} MB, {copied / 1e6:.0f} MB new) under {drive / 'inputs'}")
    return {rel: path.stat().st_size for rel, path in files.items()}


HAVE = r"""
import json, pathlib
root = pathlib.Path("/content/inputs")
print("HAVE" + json.dumps({p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()}
                          if root.exists() else {}))
"""


def upload_inputs(session, slug, files, saved):
    """Uploads the input files the VM does not hold yet to /content/inputs/, and the local copy of the job's
    working folder (if any) to /content/restore_<slug>/."""
    out = run_python(session, HAVE, capture=True).stdout
    have = json.loads(out[out.index("HAVE") + 4:].strip().splitlines()[0])
    files = {rel: path for rel, path in files.items() if have.get(rel) != path.stat().st_size}
    restore = (saved / "job.json").exists()
    if not files and not restore:
        print("inputs already on the VM")
        return
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "inputs.tar"
        with tarfile.open(archive, "w") as tar:
            for rel, path in files.items():
                tar.add(path, arcname=f"inputs/{rel}")
            if restore:
                tar.add(saved, arcname=f"restore_{slug}", filter=lambda t: None if "/images/" in t.name else t)
        size = archive.stat().st_size
        parts = []
        with open(archive, "rb") as f:
            index = 0
            while chunk := f.read(PART):
                part = Path(folder) / f"part{index:04d}"
                part.write_bytes(chunk)
                parts.append(part)
                index += 1
        print(f"uploading {size / 1e6:.0f} MB in {len(parts)} parts")
        run_python(session, f"import os; os.makedirs('/content/up_{slug}', exist_ok=True)")
        for part in parts:
            colab("upload", "-s", session, str(part), f"content/up_{slug}/{part.name}")
            part.unlink()
    run_python(session, f"""
import subprocess
subprocess.run('rm -rf /content/restore_{slug} && cat /content/up_{slug}/part* | tar -x -C /content '
               '&& rm -rf /content/up_{slug}', shell=True, check=True)
print("unpacked")
""", timeout=600)


def drive_mounted(session):
    return "MOUNTED" in run_python(session, "import os; print('MOUNTED' if os.path.isdir('/content/drive/MyDrive') "
                                            "else 'NOT')", capture=True).stdout


def ensure_session(session, gpu, high_mem, mode, consent_wait):
    if session not in colab("sessions", capture=True, check=False).stdout:
        args = ["new", "-s", session] + (["--tpu", gpu] if gpu.startswith("V") else ["--gpu", gpu])
        colab(*args + (["--high-mem"] if high_mem else []))
    if mode == "drive" and not drive_mounted(session):
        print(f"mounting Drive: accept the consent page in the browser within {consent_wait} s", flush=True)
        subprocess.run([COLAB, "drivemount", "-s", session], stdin=delayed_enter(consent_wait))
        if not drive_mounted(session):
            raise SystemExit("Drive mount failed; push again, or use --upload")


def delayed_enter(seconds):
    """A pipe that delivers one newline after `seconds` (drivemount waits for Enter after the consent page)."""
    read, write = os.pipe()

    def later():
        time.sleep(seconds)
        os.write(write, b"\n")
        os.close(write)

    threading.Thread(target=later, daemon=True).start()
    return read


def pull(session, slug, drive):
    """Download the VM's latest snapshot (upload mode) into the local Drive folder jobs/<slug>/."""
    with tempfile.TemporaryDirectory() as folder:
        got = colab("download", "-s", session, f"content/snap_{slug}.tar", f"{folder}/snap.tar", check=False, capture=True)
        if got.returncode != 0 or not Path(f"{folder}/snap.tar").exists():
            return False
        (drive / "jobs").mkdir(parents=True, exist_ok=True)
        with tarfile.open(f"{folder}/snap.tar") as tar:
            tar.extractall(drive / "jobs", filter="data")
    return True


def watch(session, slug, drive, mode):
    """Keep a kernel cell busy until the job ends; in upload mode pull a snapshot every PULL_MINUTES."""
    cell = threading.Thread(target=run_python, args=(session, WATCH.replace("__SLUG__", repr(slug))), kwargs={"timeout": 0})
    cell.start()
    while cell.is_alive():
        cell.join(PULL_MINUTES * 60)
        if mode == "upload" and pull(session, slug, drive):
            print(time.strftime("%H:%M"), "pulled snapshot", flush=True)


def push(job, args, user):
    slug = slug_of(job["name"])
    session = args.session or slug
    data, drive = Path(args.data), Path(args.drive)
    git("fetch", "--quiet", "origin", job["branch"])
    commit = git("rev-parse", f"origin/{job['branch']}")
    payload = {"name": job["name"], "repository": REPOSITORY, "branch": job["branch"], "commit": commit,
               "inputs": job.get("inputs", {}), "setup": job.get("setup", []), "commands": job["commands"]}
    names = {key: "" for key in payload["inputs"]}
    for command in payload["setup"] + payload["commands"]:
        try:
            command.format(**names)
        except (KeyError, IndexError, ValueError) as error:
            raise SystemExit(f"command fails the runner's str.format ({error!r}; write shell braces doubled): "
                             f"{command[:120]}")
    source = f"JOB = {payload!r}\n" + KERNEL.read_text(encoding="utf-8")
    mode = "upload" if args.upload else "drive"
    manifest = stage(job, user, data, drive) if mode == "drive" else {}
    ensure_session(session, args.gpu, args.high_mem, mode, args.consent_wait)
    if mode == "upload":
        upload_inputs(session, slug, plan_inputs(job, user, data), drive / "jobs" / slug)
    cfg = {"slug": slug, "vm_drive": VM_DRIVE, "mode": mode, "sources": sources_of(job, user), "manifest": manifest,
           "source": source, "sync_minutes": SYNC_MINUTES, "input_wait": args.input_wait}
    run_python(session, WRAPPER.replace("__CFG__", repr(json.dumps(cfg))), timeout=args.input_wait + 600)
    print(f"started {slug} on {session} at {job['branch']} {commit[:7]} ({mode})")
    if args.watch:
        watch(session, slug, drive, mode)


def notebook_cell(job, args, user):
    """Writes the job as one notebook cell to <drive>/cells/<slug>.py, for a browser tab that keeps the runtime
    alive (Colab Pro ends idle runtimes). In the notebook: mount Drive, then exec the file; the cell stays busy
    until the job ends, and progress goes to Drive jobs/<slug>/ every SYNC_MINUTES."""
    slug = slug_of(job["name"])
    drive = Path(args.drive)
    git("fetch", "--quiet", "origin", job["branch"])
    commit = git("rev-parse", f"origin/{job['branch']}")
    payload = {"name": job["name"], "repository": REPOSITORY, "branch": job["branch"], "commit": commit,
               "inputs": job.get("inputs", {}), "setup": job.get("setup", []), "commands": job["commands"]}
    source = f"JOB = {payload!r}\n" + KERNEL.read_text(encoding="utf-8")
    manifest = stage(job, user, Path(args.data), drive)
    cfg = {"slug": slug, "vm_drive": VM_DRIVE, "mode": "drive", "sources": sources_of(job, user), "manifest": manifest,
           "source": source, "sync_minutes": SYNC_MINUTES, "input_wait": args.input_wait}
    cell = drive / "cells" / f"{slug}.py"
    cell.parent.mkdir(parents=True, exist_ok=True)
    cell.write_text(WRAPPER.replace("__CFG__", repr(json.dumps(cfg))) + WATCH.replace("__SLUG__", repr(slug)),
                    encoding="utf-8")
    print(f"wrote {cell} ({job['branch']} {commit[:7]}); notebook cell:\n"
          f"from google.colab import drive; drive.mount('/content/drive')\n"
          f"exec(open('{VM_DRIVE}/cells/{slug}.py').read())")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("stage", "push", "notebook", "watch", "pull", "status", "fetch", "stop"))
    parser.add_argument("job")
    parser.add_argument("--user", default=os.environ.get("KAGGLE_USERNAME", "arunavganguly"))
    parser.add_argument("--session", default=None, help="Colab session name (default: the job slug)")
    parser.add_argument("--gpu", default="T4", help="T4, L4, G4, A100, H100, or V5E1 / V6E1 for a TPU")
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--upload", action="store_true", help="upload the inputs instead of using Drive")
    parser.add_argument("--watch", action="store_true", help="with push: watch after starting")
    parser.add_argument("--data", default=str(MAIN_CHECKOUT if MAIN_CHECKOUT.exists() else REPO_ROOT))
    parser.add_argument("--drive", default=os.environ.get("COLAB_DRIVE", "H:/My Drive/abstraction"))
    parser.add_argument("--consent-wait", type=int, default=240)
    parser.add_argument("--input-wait", type=int, default=3 * 3600, help="seconds to wait for Drive to sync inputs")
    args = parser.parse_args()
    with open(args.job) as f:
        job = yaml.safe_load(f)
    slug = slug_of(job["name"])
    session = args.session or slug

    if args.action == "stage":
        stage(job, args.user, Path(args.data), Path(args.drive))
    elif args.action == "push":
        push(job, args, args.user)
    elif args.action == "notebook":
        notebook_cell(job, args, args.user)
    elif args.action == "watch":
        watch(session, slug, Path(args.drive), "upload" if args.upload else "drive")
    elif args.action == "pull":
        if not pull(session, slug, Path(args.drive)):
            raise SystemExit("no snapshot pulled")
    elif args.action == "status":
        # through the file API: a watch cell keeps the kernel busy, so `exec` would wait for it
        with tempfile.TemporaryDirectory() as folder:
            for name in ("exit_code", "job.json", "console.log"):
                got = colab("download", "-s", session, f"content/work/{slug}/{name}", f"{folder}/{name}", check=False,
                            capture=True)
                if got.returncode == 0 and Path(f"{folder}/{name}").exists():
                    text = Path(f"{folder}/{name}").read_text(errors="replace")
                    shown = "\n".join(text.splitlines()[-8:]) if name == "console.log" else text
                    print(f"--- {name}\n{shown}")
    elif args.action == "fetch":
        out = Path(args.data) / "runs" / "colab" / slug
        saved = Path(args.drive) / "jobs" / slug
        if args.upload:
            with tempfile.TemporaryDirectory() as folder:
                colab("download", "-s", session, f"content/out_{slug}.tar", f"{folder}/out.tar")
                for target in (out.parent, saved.parent):
                    target.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(f"{folder}/out.tar") as tar:
                        tar.extractall(target, filter="data")
        else:
            shutil.copytree(saved, out, dirs_exist_ok=True)
        print(f"output in {out}")
    else:
        colab("stop", "-s", session)


if __name__ == "__main__":
    main()
