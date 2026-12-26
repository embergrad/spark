# PC queue on WSL (opt-in, not installed)

**Never run the 43 queued jobs in the retired `~/.local/state/ember` queue.**
Do not migrate or replay them. A bare `ember-queue run` with no state variable
defaults to that retired queue, even after a reboot. Use the pinned service for
manual starts. As `nico`, set this in every CLI, dashboard and hold environment:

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
2. Freeze submissions, drain PC work and confirm the `ember-pc` state path
   with `ember-queue status` after the export above. Once the approved change
   is on `main`, update `~/dev/spark` and restart the dashboard **together**.
   Stop the verified dashboard process first: it serves assets from disk but
   keeps Python code in memory. On a clean `main`, run
   `git -C ~/dev/spark pull --ff-only`, verify the reviewed revision and restart
   `python3 -B ~/dev/spark/dashboard/serve.py --runs ~/dev/data/openimages/runs --port 8765`
   with the export above. Check that `/?jobs` and `spark jobs` agree and that
   existing run links still open.
3. For the timing comparison, record the foreground half of an approved
   `timed` pair before stopping the foreground dispatcher. Drain again, stop
   the verified loop with Ctrl+C in its terminal and wait for exit. Investigate
   any remaining workers or busy locks. From `~/dev/spark`, with approval:

   ```sh
   sudo install -m 0644 wsl/ember-queue.service /etc/systemd/system/ember-queue.service
   sudo systemctl daemon-reload
   sudo systemctl start ember-queue.service
   systemctl status ember-queue.service
   journalctl -u ember-queue.service -b -n 20 --no-pager
   ```

4. Confirm one dispatcher, matching MainPID and `ember-pc` journal path.
   Before switching submissions, require **one passing masked job and one
   passing GPU-visible job** under the service. Verify the expected worktree,
   SDK and result paths, and confirm the GPU check actually ran on the intended
   device. The service does not inherit the foreground shell's environment.
5. Run the service half of the timed pair on the **same commit**, with the
   same command, inputs, device, warmup and synchronization. Check results
   and both Spark records. Investigate differences before comparing service
   timings with earlier numbers. Keep normal submissions frozen if checks fail.

## Start manually until an unattended restart passes

After each WSL boot, start the service manually in an attached session with
`sudo systemctl start ember-queue.service`. Leave boot startup disabled.

**Enabling the service dispatches eligible queued jobs at every distro boot**,
even when a short `wsl.exe` call starts WSL and exits. Without a session,
WSL may stop mid-job and the dispatcher won't replay it. First test an approved
restart in a disposable distro with the same setup, one queued masked job and
no attached tab. Trigger boot with a short call, let it exit and verify from
the journal and results that the job finished exactly once without a keep-alive.
If that test fails or hasn't run, keep starting manually. Only after it passes
and Integration has approval is `sudo systemctl enable ember-queue.service`
an option on the PC.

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
