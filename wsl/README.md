# PC queue on WSL (opt-in, not installed)

**Never dispatch the default `~/.local/state/ember` queue. It contains stale
work.** As `nico`, set this in every CLI, dashboard and hold launch environment:

```sh
export EMBER_QUEUE_STATE=/home/nico/.local/state/ember-pc
```

The unit pins that same path. It requires a distinct PC queue and verifies
that `dispatcher.lock`, `verify.lock` and `build.lock` are symlinks to the
same files under `~/.local/state/ember`. Never recreate or unlink them.
The shared dispatcher lock alone doesn't identify which queue is running.
The installed dispatcher still owns job environments, worktrees, locks and
orphan checks. Interrupted jobs aren't replayed; queued PC jobs remain eligible.

## Later handover by the Integration owner only

1. In a masked check, run `systemd-analyze verify "$PWD/wsl/ember-queue.service"`.
   Confirm systemd, `/mnt/c` and the unit's PATH (including `uv` and WSL
   `nvidia-smi`). Don't override a deliberate stop or another launcher.
2. Freeze submissions, drain PC work and confirm the state path with
   `ember-queue status` after the export above. Stop the verified foreground
   loop with Ctrl+C in its terminal. Wait for exit; investigate any remaining
   workers or busy locks. From the reviewed Spark root, with approval:

   ```sh
   sudo install -m 0644 wsl/ember-queue.service /etc/systemd/system/ember-queue.service
   sudo systemctl daemon-reload
   sudo systemctl start ember-queue.service
   systemctl status ember-queue.service
   journalctl -u ember-queue.service -b -n 20 --no-pager
   ```

3. Confirm one dispatcher, matching MainPID and `ember-pc` journal path,
   and a successful approved masked job in the expected worktree. Only then
   `sudo systemctl enable ember-queue.service` for future distro starts.

## Keep the current distro alive

Systemd alone doesn't keep WSL running. After submission, in an **already
attached `wsl.exe` tab** with the export above, run `exec /usr/bin/python3
-I wsl/hold.py` from the Spark root and leave the tab open. It watches the
dispatcher PID and reads one pending record every 15 seconds until the queue
drains or the dispatcher exits. It never wakes WSL or retries shutdown. Use
it again for later batches. Closing the tab or suspending Windows can interrupt work.

## Stop or roll back

Drain first. `sudo systemctl stop ember-queue.service` lasts this boot;
`sudo systemctl disable --now ember-queue.service` persists. No restart loop.
For rollback, disable, confirm exit and no survivors, remove only the installed
unit and run `sudo systemctl daemon-reload`. Leave dispatch stopped until
Integration repeats **all** the unit's `ExecStartPre` checks in the manual
launch environment, including the distinct PC queue, shared lock identities,
mounts, tools and free verification lock. If any check fails, do not dispatch.
