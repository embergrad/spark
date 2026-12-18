"""Import an untraced timing stream as a separate Spark control run."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__:
    from .run_schema import v2_errors
    from .serve import number, scan, summary
else:
    from run_schema import v2_errors
    from serve import number, scan, summary


def objects(raw):
    rows = [
        json.loads(line, parse_constant=number, parse_float=number)
        for line in raw.decode("utf-8").splitlines()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected JSON objects")
    return rows


def steps(rows, metadata):
    run, end = objects(metadata.read_bytes())
    for point in rows:
        if point.get("kind", "point") != "point":
            raise ValueError("Expected only timing points with --metadata")
        point.setdefault("kind", "point")
        if "timestamp" not in point:
            point.update(timestamp=end.get("timestamp"), timestamp_basis="window_end")
        if "call_ns" in point:
            point.setdefault("case", "step")
            point.setdefault("phase", "steady")
            point.setdefault("repetition", 1)
    return [run, *rows, end]


def import_control(root, source, target, metadata=None):
    raw = source.read_bytes()
    events = objects(raw)
    if metadata:
        events = steps(events, metadata)
    if len(events) < 2 or events[-1].get("kind") != "end":
        raise ValueError("Expected a run header and an explicit final end")
    run = events[0]
    if run.get("control_for", target) != target:
        raise ValueError("Source already identifies another target")
    key = f"control-{uuid4()}"
    digest = hashlib.sha256(raw).hexdigest()
    run.update(role="control", run_id=key, control_for=target, source_sha256=digest)
    errors = list(v2_errors(key, events))
    if errors:
        raise ValueError("; ".join(errors[:5]))
    if events[-1]["status"] == "completed" and not any(
        e.get("kind") == "point" and ("elapsed_ns" in e or "call_ns" in e) for e in events
    ):
        raise ValueError("No elapsed_ns or call_ns timing points")

    # Serialize check-and-publish across importers without creating a lock file.
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        for existing, files in scan(root).items():
            if "metrics.jsonl" not in files:
                continue
            entry, data = summary(root, existing, files["metrics.jsonl"])
            if entry.get("control_for") == target and str(data[0].get("source_sha256")).lower() == digest:
                return existing
        with TemporaryDirectory(dir=root, prefix=".import-") as tmp:
            with (Path(tmp) / "metrics.jsonl").open("x", encoding="utf-8") as out:
                for event in events:
                    print(json.dumps(event, allow_nan=False), file=out)
            Path(tmp).rename(root / key)
    finally:
        os.close(fd)
    return key


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Timing JSONL or steps.jsonl")
    parser.add_argument("--runs", type=Path, required=True, help="Watched run root")
    parser.add_argument("--control-for", required=True, help="Target directory ID")
    parser.add_argument("--metadata", type=Path, help="Run and end JSONL for bare steps")
    args = parser.parse_args()
    try:
        print(import_control(args.runs, args.source, args.control_for, args.metadata))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
