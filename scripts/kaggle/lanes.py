"""Runs training commands side by side, one lane per TPU chip or GPU, each lane working through its list in order.

A lane file (YAML, scripts/kaggle/lanes/) has the keys
  device         tpu or gpu
  deadline_h     hours after the runner starts by which every run has stopped and saved
  min_start_h    a run is not started with less time than this left (default 1.0)
  min_free_gb    host memory below which trial and guarded runs are killed, the last started first (default 0: no guard)
  start_free_gb  host memory needed to start a run once the first runs of all lanes are up (default 0)
  lanes          lane number (chip or GPU index): list of runs, each with
    run        run directory name up to the seed, e.g. s4_bridge_s4_gdos4_seed0; must match the command
    command    training command with --steps; --device (TPU), --hours and --resume are added here and {NAME} is
               replaced by the NAME=path arguments
    from_step  refuse to start unless a checkpoint at this step or later is found (a run that must be continued)
    hours      own time limit, if shorter than what the deadline leaves
    fallback   arguments added for one retry if the run stops for lack of device memory
    trial      true: a run whose memory and speed are unknown. It starts when the first run of every other lane has
               made 20 steps (or after 75 min), is killed if it has not made 100 steps after 60 min, and is the one
               that the memory guard kills
    guarded    true: started like any other run, but killed by the memory guard (a former trial run)
    after      trial run that must have made 100 steps first, with enough host memory left for a second one like it

Every run continues from its highest-step checkpoint under --search and runs/. A run already at --steps is skipped.
A failed, killed or skipped run does not stop the others; its lane goes on to the next run. Written to runs/:
lanes.json (state, steps and seconds per step of every run), lane<n>_<run>.log, mem.log.

Usage:
  python scripts/kaggle/lanes.py scripts/kaggle/lanes/<file>.yaml GAN={GAN} MERT={MERT} ... [--search /kaggle/input]
  python scripts/kaggle/lanes.py <file> NAME=path ... --check     print the commands and stop
"""
import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import yaml

from abstraction.utils.resume import latest_checkpoint

RUNS = Path("runs")
OUT_OF_MEMORY = ("out of memory", "RESOURCE_EXHAUSTED", "Out of memory")
TRIAL_WAIT_H, TRIAL_LIMIT_H = 1.25, 2.0
READY_STEPS, PROVEN_STEPS = 20, 100
GRACE_H = 0.1
TICK_S = 10


def available_gb():
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6
    except OSError:
        return float("inf")


def chip_environment(device, lane):
    if device == "gpu":
        return {"CUDA_VISIBLE_DEVICES": str(lane)}
    port = str(8476 + lane)
    return {"PJRT_DEVICE": "TPU", "TPU_VISIBLE_CHIPS": str(lane), "TPU_CHIPS_PER_PROCESS_BOUNDS": "1,1,1",
            "TPU_PROCESS_BOUNDS": "1,1,1", "TPU_PROCESS_PORT": port, "TPU_PROCESS_ADDRESSES": f"localhost:{port}",
            "CLOUD_TPU_TASK_ID": "0"}


class Run:
    def __init__(self, spec, lane, first):
        self.name, self.command, self.lane, self.first = spec["run"], spec["command"], lane, first
        self.spec, self.trial = spec, spec.get("trial", False)
        self.guarded = self.trial or spec.get("guarded", False)
        self.state, self.process, self.extra = "waiting", None, ""
        self.started = self.start_step = self.memory_before = self.memory_low = self.killed = None

    def steps_total(self):
        words = shlex.split(self.command)
        return int(words[words.index("--steps") + 1])

    def rows(self):
        """Step and elapsed seconds of the training rows this attempt has logged."""
        if self.started is None:
            return []
        folders = [p for p in RUNS.glob(f"{self.name}_*/metrics.jsonl") if p.parent.name not in self.folders_before]
        if not folders:
            return []
        rows = []
        for line in max(folders, key=lambda p: p.stat().st_mtime).read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("split") == "train":
                rows.append((row["step"], row["elapsed_s"]))
        return rows

    def progress(self):
        rows = self.rows()
        return rows[-1][0] - self.start_step if rows else 0

    def summary(self):
        rows = [r for r in self.rows() if r[0] - self.start_step >= READY_STEPS]
        speed = (rows[-1][1] - rows[0][1]) / (rows[-1][0] - rows[0][0]) if len(rows) > 1 else None
        return {"run": self.name, "lane": self.lane, "state": self.state, "extra": self.extra,
                "start_step": self.start_step, "last_step": rows[-1][0] if rows else None,
                "seconds_per_step": speed and round(speed, 3)}


class Runner:
    def __init__(self, plan, inputs, search):
        self.plan, self.inputs, self.search = plan, inputs, search
        self.begin = time.time()
        self.lanes = {lane: [Run(spec, lane, i == 0) for i, spec in enumerate(specs)]
                      for lane, specs in plan["lanes"].items()}
        self.runs = [run for lane in self.lanes.values() for run in lane]
        self.by_name = {run.name: run for run in self.runs}
        self.last_guard = self.last_log = 0

    def elapsed(self):
        return (time.time() - self.begin) / 3600

    def left(self):
        return self.plan["deadline_h"] - self.elapsed()

    def say(self, text):
        print(f"[lanes {self.elapsed():5.2f} h] {text}", flush=True)

    def arguments(self, run, checkpoint):
        hours = min(self.left(), run.spec.get("hours", float("inf")))
        words = [word.format(**self.inputs) for word in shlex.split(run.command)]
        words += (["--device", "xla"] if self.plan["device"] == "tpu" else []) + shlex.split(run.extra)
        words += ["--hours", f"{hours:.3f}"]
        return words + (["--resume", str(checkpoint)] if checkpoint else [])

    def finish(self, run, state):
        run.state = state
        self.say(f"lane {run.lane} {run.name}: {state} {run.summary()}")
        with open(RUNS / "lanes.json", "w") as f:
            json.dump([r.summary() for r in self.runs], f, indent=1)

    def may_start(self, run):
        """True, False (wait) or the reason the run is given up."""
        if self.left() < self.plan.get("min_start_h", 1.0):
            return "not started, no time left"
        free = available_gb()
        if not run.trial:
            return run.first or free >= self.plan.get("start_free_gb", 0)
        if "after" in run.spec:
            other = self.by_name[run.spec["after"]]
            if other.state not in ("waiting", "running"):
                return f"not started, {other.name} {other.state}"
            if other.state == "waiting" or other.progress() < PROVEN_STEPS:
                return False
            added = max(other.memory_before - other.memory_low, 0)
            return free >= max(1.5 * added, added + self.plan.get("min_free_gb", 0))
        others = [lane[0] for lane in self.lanes.values() if lane and not lane[0].trial]
        up = all(r.state not in ("waiting", "running") or r.progress() >= READY_STEPS for r in others)
        return up or self.elapsed() >= TRIAL_WAIT_H

    def start(self, run):
        checkpoint, step = latest_checkpoint(run.name, [*self.search, RUNS])
        if step < run.spec.get("from_step", 0):
            return self.finish(run, f"refused, best checkpoint is at step {step}")
        if step >= run.steps_total():
            return self.finish(run, "complete already")
        run.start_step, run.started, run.killed = step, time.time(), None
        run.folders_before = {p.name for p in RUNS.glob(f"{run.name}_*")}
        run.memory_before = run.memory_low = available_gb()
        words = self.arguments(run, checkpoint)
        run.log = RUNS / f"lane{run.lane}_{run.name}.log"
        run.log_start = run.log.stat().st_size if run.log.exists() else 0
        with open(run.log, "a") as log:
            run.process = subprocess.Popen(words, stdout=log, stderr=subprocess.STDOUT,
                                           env={**os.environ, **chip_environment(self.plan["device"], run.lane)})
        run.state = "running"
        self.say(f"lane {run.lane} start from step {step}: {shlex.join(words)}")

    def kill(self, run, reason):
        run.killed = reason
        run.process.terminate()
        try:
            run.process.wait(60)
        except subprocess.TimeoutExpired:
            run.process.kill()
            run.process.wait()

    def check(self, run):
        """Follows a running run; returns True while it runs."""
        if run.process.poll() is None:
            hours = (time.time() - run.started) / 3600
            run.memory_low = min(run.memory_low, available_gb())
            if self.left() < -GRACE_H:
                self.kill(run, "killed at the deadline")
            elif "hours" in run.spec and hours > run.spec["hours"] + GRACE_H:
                self.kill(run, "killed at its time limit")
            elif run.trial and hours > TRIAL_LIMIT_H and run.progress() < PROVEN_STEPS:
                self.kill(run, f"killed, fewer than {PROVEN_STEPS} steps in {TRIAL_LIMIT_H:g} h")
            else:
                return True
        if run.killed or run.process.returncode == 0:
            self.finish(run, run.killed or "ended")
            return False
        with open(run.log, "rb") as log:
            log.seek(run.log_start)
            text = log.read().decode(errors="replace")
        if any(message in text for message in OUT_OF_MEMORY) and run.spec.get("fallback") and not run.extra:
            self.say(f"lane {run.lane} {run.name}: out of device memory, retry with {run.spec['fallback']}")
            run.extra = run.spec["fallback"]
            self.start(run)
            return run.state == "running"
        self.finish(run, f"failed ({run.process.returncode}): {text.strip().splitlines()[-1:]}")
        return False

    def guard(self):
        free = available_gb()
        if time.time() - self.last_log > 300:
            self.last_log = time.time()
            with open(RUNS / "mem.log", "a") as f:
                f.write(f"{time.strftime('%H:%M')} {free:.1f} GB available\n")
        if time.time() - self.last_guard < 30 or free >= self.plan.get("min_free_gb", 0):
            return
        self.last_guard = time.time()
        trials = [r for r in self.runs if r.guarded and r.state == "running"]
        if trials:
            victim = max(trials, key=lambda r: r.started)
            self.kill(victim, f"killed, {free:.1f} GB of host memory left")

    def run(self):
        try:
            while any(self.lanes.values()):
                self.guard()
                for queue in self.lanes.values():
                    if not queue:
                        continue
                    run = queue[0]
                    if run.state == "waiting":
                        answer = self.may_start(run)
                        if answer is True:
                            self.start(run)
                        elif answer is not False:
                            self.finish(run, answer)
                    elif run.state == "running":
                        self.check(run)
                    if run.state not in ("waiting", "running"):
                        queue.pop(0)
                time.sleep(TICK_S)
        finally:
            for run in self.runs:
                if run.state == "running" and run.process.poll() is None:
                    self.kill(run, "killed, the runner stopped")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan")
    parser.add_argument("inputs", nargs="*", metavar="NAME=path")
    parser.add_argument("--search", nargs="*", default=["/kaggle/input"], help="directories searched for checkpoints")
    parser.add_argument("--check", action="store_true", help="print every command and stop")
    args = parser.parse_args()
    with open(args.plan) as f:
        plan = yaml.safe_load(f)
    RUNS.mkdir(exist_ok=True)
    runner = Runner(plan, dict(item.split("=", 1) for item in args.inputs), args.search)
    if len(runner.by_name) != len(runner.runs):
        raise SystemExit("a run is listed twice; one run lives in one place")
    if args.check:
        for run in runner.runs:
            checkpoint, step = latest_checkpoint(run.name, [*args.search, RUNS])
            print(f"lane {run.lane} {run.name} from step {step} of {run.steps_total()}\n  "
                  + shlex.join(runner.arguments(run, checkpoint)))
        return
    runner.run()
    states = [run.summary() for run in runner.runs]
    print(json.dumps(states, indent=1))
    if not any(s["last_step"] or s["state"] == "complete already" for s in states):
        raise SystemExit("no run made any progress")


if __name__ == "__main__":
    main()
