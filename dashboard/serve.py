"""Read-only Spark dashboard for local experiment directories."""

import argparse
import json
import math
import os
import re
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

if __package__:
    from . import jobs
    from .controls import compare
    from .run_schema import read_run
else:
    import jobs
    from controls import compare
    from run_schema import read_run

FILES = ("metrics.jsonl", "gpu.jsonl", "telemetry.jsonl", "trace.jsonl", "diagnostics.jsonl")
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/spark.svg": ("spark.svg", "image/svg+xml"),
    "/style.css": ("style.css", "text/css"),
}
ROOT = Path(__file__).resolve().parent


def scan(directory):
    """Expose direct runs and one optional grouping level only."""
    runs = {}

    def visit(parent, grouped=False):
        for path in parent.iterdir():
            if path.name.startswith(".") or path.is_symlink() or not path.is_dir():
                continue
            files = {}
            for name in FILES:
                file = path / name
                if file.is_file() and not file.is_symlink():
                    stat = file.stat()
                    files[name] = f"{stat.st_size}-{stat.st_mtime_ns}"
            if files:
                runs[path.relative_to(directory).as_posix()] = files
            elif not grouped:
                visit(path, True)

    if directory.is_dir():
        visit(directory)
    return runs


def number(text):
    n = float(text)
    if not math.isfinite(n):
        raise ValueError("nonfinite")
    return n


def records(path):
    events = []
    skipped = 0
    with path.open("rb") as stream:
        for line in stream:
            try:
                event = json.loads(line, parse_constant=number, parse_float=number)
                if not isinstance(event, dict):
                    raise TypeError()
                events.append(event)
            except (TypeError, ValueError, RecursionError):
                if line.endswith(b"\n"):
                    skipped += 1
    return {"events": events, "skipped": skipped}


# Config keys that describe the framework, build or capture rather than the workload.
NOT_WORKLOAD = {
    "mode", "framework", "ember", "torch", "numpy", "source_ember", "backend", "compile_mode",
    "version", "mojo", "sdk", "cuda", "cudnn", "device", "environment", "revision", "command",
    "trainer_sha256", "extension_sha256", "binary_sha256", "traced", "trace_window",
    "trace_start", "trace_steps", "sampling_interval_s", "position", "classes",
}
BUILD = ("trainer_sha256", "extension_sha256", "binary_sha256")


def median(values):
    values = sorted(values)
    n = len(values)
    return (values[(n - 1) // 2] + values[n // 2]) / 2 if n else None


def overview(header, events):
    """Table columns and baseline identity for one run, from its metrics events."""
    metrics = [e for e in events if e.get("kind") == "metric"]
    stamps = [e["timestamp"] for e in events if isinstance(e.get("timestamp"), str)]
    end = next((e for e in reversed(events) if e.get("kind") == "end"), None)
    out = {"started": stamps[0] if stamps else None, "last": stamps[-1] if stamps else None, "has_end": end is not None}
    splits = sorted({"val" if e.get("split") == "validation" else e["split"] for e in metrics if isinstance(e.get("split"), str)})
    out["splits"] = splits
    rate = lambda e: e.get("samples_per_s") if isinstance(e.get("samples_per_s"), (int, float)) else (
        e["samples"] / e["elapsed_s"] if isinstance(e.get("samples"), (int, float)) and isinstance(e.get("elapsed_s"), (int, float)) and e["elapsed_s"] > 0 else None)
    throughput = [r for r in map(rate, (e for e in metrics if e.get("split") == "train")) if r]
    out["throughput"] = median(throughput)
    for split in ("val", "test"):
        scored = [e for e in metrics if ("val" if e.get("split") == "validation" else e.get("split")) == split]
        for name in ("map50", "accuracy"):
            values = [e for e in scored if isinstance(e.get(name), (int, float))]
            if values:
                top = max(values, key=lambda e: e[name])
                out["best"] = {"metric": name, "value": top[name], "epoch": top.get("epoch"), "split": split}
                break
        if "best" in out:
            break
    epochs = [e["epoch"] for e in metrics if isinstance(e.get("epoch"), int)]
    out["epoch"] = max(epochs) if epochs else None
    out["epochs"] = header.get("epochs") if isinstance(header.get("epochs"), int) else None
    if end and isinstance(end.get("elapsed_s"), (int, float)):
        out["elapsed_s"] = end["elapsed_s"]
    elif len(stamps) > 1:
        try:
            out["elapsed_s"] = (datetime.fromisoformat(stamps[-1].replace("Z", "+00:00")) - datetime.fromisoformat(stamps[0].replace("Z", "+00:00"))).total_seconds()
        except ValueError:
            pass
    # A version 1 detection evaluation wrote only a run header and one test result.
    out["standalone"] = len(events) == 2 and events[0].get("kind") == "run" and splits == ["test"] and "map50" in events[1]
    config = header.get("config") if isinstance(header.get("config"), dict) else {}
    framework = header.get("framework") if isinstance(header.get("framework"), dict) else {}
    out["framework"] = {k: framework.get(k) for k in ("name", "version", "mode", "compile_mode")}
    dataset = header.get("dataset")
    name = dataset.get("name") if isinstance(dataset, dict) else dataset if isinstance(dataset, str) else config.get("dataset")
    out["dataset"] = name if isinstance(name, str) else None
    out["model"] = config.get("model") if isinstance(config.get("model"), str) else None
    if splits and out["dataset"] and out["model"]:
        manifest = dataset.get("manifest_sha256") if isinstance(dataset, dict) else None
        workload = {k: v for k, v in config.items() if k not in NOT_WORKLOAD}
        workload.update(seed=header.get("seed", config.get("seed")), epochs=out["epochs"], dataset=out["dataset"], splits=splits)
        if manifest:
            workload["manifest_sha256"] = manifest
        repos = header.get("repos") if isinstance(header.get("repos"), dict) else {}
        build = {k: header.get(k) or config.get(k) for k in BUILD}
        build.update(version=framework.get("version"), compiler=(header.get("compiler") or {}).get("version") if isinstance(header.get("compiler"), dict) else None,
                     repos={n: r.get("commit") for n, r in repos.items() if isinstance(r, dict)})
        out["_match"] = (workload, build)
    return out


def framework_label(f):
    # Legacy configs reuse "mode" for benchmark names; only label known frameworks and modes.
    if not f.get("name") and not re.search(r"ember|torch|eager|graph|compile|cuda", str(f.get("mode") or "")):
        return None
    words = []
    for part in (f.get(k) for k in ("name", "mode", "compile_mode")):
        for word in str(part or "").replace("torch", "pytorch").replace("pypytorch", "pytorch").split():
            if word not in words:
                words.append(word)
    return " ".join(words) or "unknown framework"


def same_workload(a, b):
    """Every setting both runs record must agree; the core identity must agree even when missing."""
    core = ("dataset", "model", "seed", "epochs", "splits", "precision", "batch_size", "image_size", "optimizer", "lr")
    if any(a.get(k) != b.get(k) for k in core):
        return False
    return all(a[k] == b[k] for k in a.keys() & b.keys())


def baselines(entries):
    """Suggest a matched baseline: same workload on another framework, mode or build."""
    pool = [e for e in entries.values() if "_match" in e and e.get("has_end") and e.get("end_status") in (None, 0, "0", "completed", "passed", "success") and not e.get("issue")]
    for entry in entries.values():
        if "_match" not in entry:
            continue
        workload, build = entry["_match"]
        found = []
        for other in pool:
            if other is entry or not same_workload(workload, other["_match"][0]):
                continue
            mine, theirs = entry["framework"], other["framework"]
            if mine.get("name") != theirs.get("name"):
                tier, why = 0, f"{framework_label(theirs)} instead of {framework_label(mine)}"
            elif (mine.get("mode"), mine.get("compile_mode")) != (theirs.get("mode"), theirs.get("compile_mode")):
                tier, why = 1, f"{framework_label(theirs)} instead of {framework_label(mine)}"
            else:
                changed = [k for k in build if build[k] != other["_match"][1].get(k) and (build[k] or other["_match"][1].get(k))]
                if not changed:
                    continue  # Same framework and build: a repeat, not a baseline.
                tier, why = 2, "same framework, different " + ", ".join(k.replace("_sha256", "").replace("_", " ") for k in changed)
            found.append((tier, -datetime_key(other.get("started")), other["id"], why))
        found.sort()
        if found:
            same = "Same dataset, model, settings and seed"
            entry["_baselines"] = [{"id": i, "reason": f"{same}; {why}"} for _, _, i, why in found[:20]]
            entry["baseline"] = entry["_baselines"][0]
    for entry in entries.values():
        entry.pop("_match", None)
        if isinstance(entry.get("framework"), dict):
            entry["framework"] = framework_label(entry["framework"])
        if entry.get("has_end"):
            entry.pop("last", None)


def datetime_key(stamp):
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return 0


@lru_cache(maxsize=4096)
def summary(root, key, version):
    """Cache the index by metrics file version, never by telemetry updates."""
    data = records(root / key / "metrics.jsonl")
    events = data["events"]
    info = read_run(key, data)
    header = info.get("header", {})
    end = next((e for e in reversed(events) if e.get("kind") == "end"), {})
    entry = {"end_status": end.get("status"), **overview(header, events)}
    if info.get("issues"):
        entry["issue"] = info["issues"][0]
    if info.get("unsupported"):
        entry["end_status"] = None
    if header.get("schema") != 2:
        return entry, None
    entry.update(schema=2, role=header.get("role"))
    if entry["role"] == "control" and isinstance(header.get("control_for"), str):
        entry["control_for"] = header["control_for"]
    points = []
    if not entry.get("issue") and entry["end_status"] == "completed":
        points = [e for e in events if e.get("kind") == "point"]
    return entry, (header, points)


def history(root, runs):
    entries, measurements = {}, {}
    for key, files in runs.items():
        entry = entries[key] = {"id": key, "files": files}
        if "metrics.jsonl" not in files:
            continue
        try:
            fields, points = summary(root, key, files["metrics.jsonl"])
        except OSError:
            continue
        entry.update(fields)
        if points:
            measurements[key] = points
    seen = set()
    for key in sorted(measurements):
        entry = entries[key]
        if "control_for" not in entry:
            continue
        target = entry["control_for"]
        if entry.get("issue") or "trace.jsonl" in entry["files"]:
            entry["excluded"] = entry.get("issue") or "Trace present on control"
            continue
        identity = (target, measurements[key][0]["source_sha256"].lower())
        if identity in seen:
            entry["excluded"] = "Duplicate source"
            continue
        seen.add(identity)
        if target not in measurements or entries[target].get("role") == "control":
            entry["excluded"] = "No matching v2 target"
        elif entry["end_status"] != "completed":
            entry["excluded"] = "Control did not complete"
        elif entries[target].get("issue") or entries[target]["end_status"] != "completed":
            entry["excluded"] = "Target invalid or incomplete"
        else:
            entry.update(compare(measurements[target], measurements[key]))
    baselines(entries)
    return list(entries.values())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, content):
        self.send_response(200)
        self.send_header("Content-Type", content + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        host = self.headers.get("Host", "").split(":")[0]
        if host not in ("localhost", "127.0.0.1"):
            self.send_error(403)
            return
        url = urlsplit(self.path)
        if url.path in STATIC:
            name, mime = STATIC[url.path]
            self.send((ROOT / name).read_bytes(), mime)
            return
        try:
            params = parse_qs(url.query, keep_blank_values=True)
            state = self.server.queue_state
            if url.path == "/api/jobs":
                if not state:
                    self.send_error(503, "No queue configured")
                    return
                data = jobs.snapshot(state, scan, params.get("id", [None])[0])
                self.send(json.dumps(data).encode(), "application/json")
                return
            # The timing runner starts its own private server to verify receipts.
            # Only pause the ordinary dashboard, before doing any history scan.
            if state and not os.environ.get("EMBER_QUEUE_JOB") and (state / "build.paused").exists():
                self.send_error(423, "Timed job in progress")
                return
            root = self.server.runs
            if "job" in params:
                if not state:
                    self.send_error(404)
                    return
                root = jobs.run_root(state, jobs.read_job(state, params["job"][0]))
                if not root:
                    self.send_error(404)
                    return
            runs = scan(root)
            if url.path == "/api/baselines":
                key = params.get("run", [""])[0]
                entry = next((e for e in history(root, runs) if e["id"] == key), None)
                if entry is None:
                    self.send_error(404)
                    return
                data = entry.get("_baselines", [])
            elif url.path == "/api/runs":
                data = [{k: v for k, v in e.items() if k != "_baselines"} for e in history(root, runs)]
                data.sort(
                    key=lambda entry: max(
                        int(v.split("-")[1]) for v in entry["files"].values()
                    ),
                    reverse=True,
                )
            elif url.path == "/api/file":
                key = params.get("run", [""])[0]
                name = params.get("file", [""])[0]
                if name not in runs.get(key, {}):
                    self.send_error(404)
                    return
                data = records(root / key / name)
                if name == "metrics.jsonl":
                    data.update(read_run(key, data))
            else:
                self.send_error(404)
                return
            self.send(json.dumps(data, allow_nan=False).encode(), "application/json")
        except KeyError:
            self.send_error(404)
        except (OSError, ValueError):
            self.send_error(503)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, default=Path.home() / "dev/data/openimages/runs"
    )
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.runs = args.runs.expanduser().resolve()
        server.queue_state = jobs.queue_state() if os.environ.get("EMBER_QUEUE_STATE") else None
        print(
            f"Spark http://127.0.0.1:{server.server_port} · {server.runs}", flush=True
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
