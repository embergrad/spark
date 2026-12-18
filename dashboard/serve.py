"""Read-only Spark dashboard for local experiment directories."""

import argparse
import json
import math
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

if __package__:
    from .controls import compare
    from .run_schema import read_run
else:
    from controls import compare
    from run_schema import read_run

FILES = ("metrics.jsonl", "gpu.jsonl", "telemetry.jsonl", "trace.jsonl", "diagnostics.jsonl")
STATIC = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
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


@lru_cache(maxsize=1024)
def summary(root, key, version):
    """Cache the index by metrics file version, never by telemetry updates."""
    data = records(root / key / "metrics.jsonl")
    events = data["events"]
    info = read_run(key, data)
    header = info.get("header", {})
    end = next((e for e in reversed(events) if e.get("kind") == "end"), {})
    entry = {"end_status": end.get("status")}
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
            runs = scan(self.server.runs)
            if url.path == "/api/runs":
                data = history(self.server.runs, runs)
                data.sort(
                    key=lambda entry: max(
                        int(v.split("-")[1]) for v in entry["files"].values()
                    ),
                    reverse=True,
                )
            elif url.path == "/api/file":
                params = parse_qs(url.query)
                key = params.get("run", [""])[0]
                name = params.get("file", [""])[0]
                if name not in runs.get(key, {}):
                    self.send_error(404)
                    return
                data = records(self.server.runs / key / name)
                if name == "metrics.jsonl":
                    data.update(read_run(key, data))
            else:
                self.send_error(404)
                return
            self.send(json.dumps(data, allow_nan=False).encode(), "application/json")
        except OSError:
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
        print(
            f"Spark http://127.0.0.1:{server.server_port} · {server.runs}", flush=True
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
