"""Keep an already attached WSL session open until the Ember queue drains."""

import json
import os
import select
import subprocess
from pathlib import Path


def pending(record: Path) -> bool:
    return json.loads(record.read_text())["state"] in ("queued", "running")


def hold(queue: Path, pid: int) -> None:
    if pid <= 1:
        raise SystemExit("No active ember-queue.service dispatcher")
    fd = os.pidfd_open(pid)
    try:
        dispatcher = select.poll()
        dispatcher.register(fd, select.POLLIN)
        while True:
            # The dispatcher atomically replaces records. Follow just one pending
            # record during long runs, then rescan to include later submissions.
            for record in sorted(queue.iterdir(), reverse=True):
                if record.match("j*.json") and pending(record):
                    break
            else:
                return
            while pending(record):
                if dispatcher.poll(15_000):
                    raise SystemExit("Dispatcher exited; inspect the queue before resuming")
    finally:
        os.close(fd)


if __name__ == "__main__":
    state = Path.home() / ".local/state/ember-pc"
    if os.environ.get("EMBER_QUEUE_STATE") != str(state):
        raise SystemExit(f"Set EMBER_QUEUE_STATE={state} for the PC dispatcher")
    pid = subprocess.check_output(
        ["systemctl", "show", "--property=MainPID", "--value", "ember-queue.service"]
    )
    hold(state / "queue", int(pid))
