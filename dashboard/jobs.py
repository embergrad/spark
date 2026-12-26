"""Read ember-queue's atomic job records. Only the dispatcher changes state."""

import json
import os
import re
from pathlib import Path

PRIORITY = ("alpha", "sdk", "stable", "other")
# Only the backend's numeric IDs count toward the next submission. Imported
# records can have suffixes and participate in dispatch and dependencies too.
NUMERIC_ID = re.compile(r"j[0-9]{4,}")
JOB_ID = re.compile(r"j[0-9]{4}[A-Za-z0-9_]*")
PUBLIC_REASON = re.compile(
    r"command exited -?[0-9]+|timeout after [0-9]+ min|prepare failed|"
    r"left background processes; they were killed|command modified tracked files|"
    r"dispatcher stopped mid-run|inputs changed: tree is not at the frozen revision and preparation|"
    rf"prerequisite not passed: {JOB_ID.pattern}(?:, {JOB_ID.pattern})*"
)


def queue_state():
    # The retired and current queues can share locks. Never guess which to use.
    path = os.environ.get("EMBER_QUEUE_STATE")
    if not path or not Path(path).is_absolute() or not (Path(path) / "queue").is_dir():
        raise ValueError("Set EMBER_QUEUE_STATE to the absolute path of the existing queue state")
    state = Path(path).resolve()
    pc = Path.home() / ".local/state/ember-pc"
    retired = pc.with_name("ember")
    if pc.is_dir():
        if (retired / "queue").is_dir() and (state / "queue").samefile(retired / "queue"):
            raise ValueError("Refusing the retired queue; use ember-pc")
        if (pc / "queue").is_dir() and (state / "queue").samefile(pc / "queue"):
            if not state.samefile(pc):
                raise ValueError("Use the ember-pc state directory, not a linked queue")
            for name in ("dispatcher.lock", "verify.lock", "build.lock"):
                lock = pc / name
                if not lock.is_symlink() or not lock.is_file() or not lock.samefile(retired / name):
                    raise ValueError(f"Refusing ember-pc with unshared {name}")
    return state


def exclusive_owner(path):
    """Inspect the lock without contending with the dispatcher or a worker."""
    lock = path.stat()
    key = f"{os.major(lock.st_dev):02x}:{os.minor(lock.st_dev):02x}:{lock.st_ino}"
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        if fields[1:4] == ["FLOCK", "ADVISORY", "WRITE"] and fields[5] == key:
            return Path("/proc") / fields[4]
    return None


def dispatcher(state):
    try:
        proc = exclusive_owner(state / "dispatcher.lock")
        if not proc:
            return "stopped"
        if b"run" not in (proc / "cmdline").read_bytes().split(b"\0"):
            return "unknown"
        for pair in (proc / "environ").read_bytes().split(b"\0"):
            if pair.startswith(b"EMBER_QUEUE_STATE="):
                return "running" if state.samefile(os.fsdecode(pair.split(b"=", 1)[1])) else "stopped"
        return "running" if state.samefile(Path.home() / ".local/state/ember") else "stopped"
    except OSError:
        return "unknown"


def timing_reserved(state, status=None):
    if not (state / "build.paused").exists():
        return False
    if (status or dispatcher(state)) != "stopped":
        return True
    # Ignore the stale marker. A surviving worker's exclusive timing lock is
    # independent evidence of a live measurement, even without a dispatcher.
    try:
        return exclusive_owner(state / "build.lock") is not None
    except FileNotFoundError:
        return False
    except OSError:
        return True


def read_job(state, job_id):
    if not JOB_ID.fullmatch(job_id):
        raise KeyError(job_id)
    path = state / "queue" / (job_id + ".json")
    if path.is_symlink() or not path.is_file():
        raise KeyError(job_id)
    job = json.loads(path.read_text())
    if job["id"] != job_id:
        raise ValueError(f"Mismatched job ID in {path}")
    return job


def run_root(state, job):
    """A job may declare a runs directory only inside its private output."""
    if job["state"] in ("running", "queued"):
        return None
    rel = Path(job.get("env", {}).get("SPARK_JOB_RUNS", "runs"))
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        return None
    root = state / "results" / job["id"] / "out" / rel
    if root.resolve() != root or not root.is_dir():
        return None
    return root


def snapshot(state, scan, job_id=None):
    """Mirror next_ready's order, never call it: it also writes blocked records."""
    status = dispatcher(state)
    timed = timing_reserved(state, status)
    records = {p.stem: read_job(state, p.stem) for p in (state / "queue").glob("j*.json")
               if JOB_ID.fullmatch(p.stem) and not p.is_symlink()}
    if job_id is not None and job_id not in records:
        raise KeyError(job_id)
    running, ready, waiting, final = [], [], [], []
    for key, record in records.items():
        # Never return shell commands, preparation, paths to inputs or the environment.
        job = {k: record.get(k) for k in (
            "id", "title", "by", "repo", "rev", "toolchain", "kind", "gpu", "release",
            "state", "submitted", "started", "finished", "rc",
        )}
        # A backend exception can quote a preparation command or a private path.
        reason = record.get("reason") or ""
        if reason and not PUBLIC_REASON.fullmatch(reason):
            reason = "Worktree setup failed" if reason.startswith("tree:") else "See local queue diagnostics"
        job.update(position=None, after=record.get("after", []), reason=reason,
                   results=str(state / "results" / key), runs=[], verdict=None)
        if job["state"] == "running":
            running.append(job)
        elif job["state"] == "queued":
            deps = [(dep, records.get(dep, {}).get("state", "missing")) for dep in job["after"]]
            pending = [dep for dep, status in deps if status in ("queued", "running")]
            bad = [f"{dep} ({status})" for dep, status in deps if status not in ("passed", "queued", "running")]
            if bad or pending:
                job["reason"] = "Prerequisite not passed: " + ", ".join(bad) if bad else "Waiting for " + ", ".join(pending)
                waiting.append(job)
            else:
                ready.append(job)
        else:
            final.append(job)
    ready.sort(key=lambda j: (PRIORITY.index(j["release"]), j["id"]))
    for rank, job in enumerate(ready, 1):
        job["position"] = rank
    waiting.sort(key=lambda j: j["id"])
    final.sort(key=lambda j: (j["finished"] or "", j["id"]), reverse=True)
    if job_id is None:
        jobs = running + ready + waiting + final[:15]
    else:
        jobs = [j for j in running + ready + waiting + final if j["id"] == job_id]
        root = run_root(state, records[job_id]) if not timed else None
        if root:
            jobs[0]["runs"] = sorted(scan(root))
            report = root.parent / "report.json"
            if report.is_file() and not report.is_symlink():
                try:
                    data = json.loads(report.read_text())
                    if isinstance(data, dict) and isinstance(data.get("verdict"), str):
                        jobs[0]["verdict"] = data["verdict"]
                except (OSError, ValueError):
                    pass  # A failed run may leave an incomplete report.
    return {"dispatcher": status, "timed": timed, "jobs": jobs}
