# Command line

Installing Dromeus provides the `dromeus` command (also `python -m dromeus`).
Each command makes one library call: anything the command does, you can also do
from Python.

| Command | Does | Library call |
| --- | --- | --- |
| `dromeus plan` | Writes the group's shared plan | `make_plan` |
| `dromeus check` | Checks a plan against your task and this machine, offline | `check_plan` |
| `dromeus doctor` | Checks that this machine is ready to run a node | — |
| `dromeus run` | Joins the group and trains every round | `Node.run` |
| `dromeus watch` | Follows a node's rounds, loss and consensus distance | — |

## Pointing at your task

`plan`, `check`, `run` and `doctor` take `--task module:callable`. Dromeus
imports `module` from the current directory, as `python -m` would, and calls
`callable()` with no arguments. It may return:

- the `TrainingTask`, enough for `plan`, `check` and `doctor`;
- `(TrainingTask, LocalData)`, which `run` needs, since a running node trains on
  its own records.

The [example](../examples/custom_training.py) has both: `task()` and `setup()`.

## `dromeus plan`

```bash
dromeus plan plan.yaml --task my_training:task --run-id regression-2026-11 \
  --num-nodes 4 --num-rounds 20 --steps-per-round 10
```

Prints the plan hash. The plan pins the AXL build bundled with Dromeus; pass
`--axl-version` to name another (required where no AXL is bundled). Uses the default NoLoCo and transport settings, without
privacy or divergence warnings. For those, call `dromeus.make_plan` from Python
(see [Write the shared plan](application-training.md#write-the-shared-plan)).

## `dromeus check`

```bash
dromeus check --plan plan.yaml --task my_training:task
```

Confirms that the task fingerprint in the plan (model, loss, code, batch
structure and optimizer) matches your task
and that this machine has the Dromeus and PyTorch versions the plan names.
Prints the plan hash, so nodes can compare it. Doesn't touch the network.

## `dromeus doctor`

```bash
dromeus doctor --config node.yaml [--task my_training:task]
```

Runs these checks and prints one line for each, with a fix for anything not OK:

| Check | Fails when |
| --- | --- |
| `config` | The node configuration is invalid (no other check runs) |
| `plan` | The plan can't be read, or names other Dromeus or PyTorch versions |
| `axl build` | Warning only: the plan pins an AXL build other than the bundled one, or none is bundled. Doctor can't see which build the running bridge is. |
| `resume` | `output_dir` holds a run this node can't resume: a completed run, another plan's run or a private run. When OK, it says whether the node starts a new run or resumes one, and from which round. |
| `task` | With `--task`: the plan was made from a different task |
| `axl bridge` | Nothing answers at `axl_bridge_url` |
| `node key` | The AXL bridge doesn't report this node's public key |
| `peers` | No AXL peer link is up |
| `invitation` | Participants only, and not when resuming: the invitation is invalid, for another plan, or expired. Not delivered yet is a warning. |
| `clock` | The system clock isn't NTP-synchronized. On Linux this is read from `timedatectl`; elsewhere it's a warning that asks you to confirm NTP is on. |

## `dromeus run`

```bash
dromeus run --config node.yaml --task my_training:setup
```

Shows progress as the run goes, then prints the run ID, committed rounds and
manifest hash when the run completes. On a terminal, the rounds move one
progress bar with the latest loss and consensus distance, and other events (the
group forming, a resume, the result) print as lines above it:

```text
group formed: manifest 16b481e1029c8c59
training:  35%|█████▎         | 7/20 [00:00<00:01,  7.73round/s, loss=0.005046, distance=0.0178]
```

When output goes to a file, it prints one line per event instead, as
`dromeus watch` does. The same events go to the node's event log, so
`dromeus watch` can follow a node from another terminal.

If the run fails, `run` exits with 5. Every node prints `run failed in round N:`
and the reason, then the same error as one line on stderr. A node whose own
round failed names the reason; the others name the peer that failed:

```text
run failed in round 0: pair round deadline exceeded
```

```text
run failed in round 0: peer 68288ff26a25c14a40e022e16651dd41df8574a31734aa00745769f1e922849a failed at round 0: PairCommitError: pair round deadline exceeded
dromeus: peer 68288ff26a25c14a40e022e16651dd41df8574a31734aa00745769f1e922849a failed at round 0: PairCommitError: pair round deadline exceeded
```

If `output_dir` holds an unfinished run of the same plan, `run` resumes it
instead of forming a new group. After a node fails, restart every node with the
same command; see
[If a node fails](application-training.md#if-a-node-fails). A resumed node
prints:

```text
node started: run w7-live-3 as participant
resuming run w7-live-3 (restart 1): waiting for every member to restart
group resumed: continuing from round 1
group formed: manifest cf4e10a8de733eba
```

To stop a node that runs in the background, send it SIGTERM with `kill PID`;
Ctrl-C stops one in a terminal. Either way the node saves its state, logs
`run failed: node stopped before the run completed`, and exits with 143
(SIGTERM) or 130 (Ctrl-C). Stopping any node stops the whole group.

## `dromeus watch`

```bash
dromeus watch --output-dir runs/regression/node-0
```

Shows each event as the node writes it, like `dromeus run`: a progress bar for
the rounds on a terminal, and otherwise one line per event: formation, each
committed round (loss, public evaluation metrics, round time, peer), each
consensus distance, and a resume. It waits for the log to appear and stops when the run completes, or
fails and the node exits. If the node stops without logging a result (killed, or
an error before formation), `watch` prints `run failed: the node stopped without
logging a result` and exits with 5; the node's own output says why. `--once`
prints what is logged so far and exits.

A restarted node appends to the same log. `watch` shows the earlier failure, then
the restart, and its exit code reflects the latest start.

While a node runs it holds a lock on `output_dir/node.lock`, so two nodes can't
share a `output_dir`: the second stops with an input error.

## Errors and exit codes

Errors print as one line on stderr. Add `--debug` for the full traceback.

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Unexpected error: a bug, or an exception from your task code |
| 2 | Malformed command line |
| 3 | Invalid input: node configuration, plan, task or privacy settings (`ConfigError`, `PlanError`, `TaskError`, `PrivacyError`) |
| 4 | The group didn't form (`FormationError`) |
| 5 | The run failed after formation (`RunError`); also `watch` when the run failed |
| 6 | `doctor` found a failing check |
| 130 | Interrupted with Ctrl-C |
| 143 | Stopped with SIGTERM (`kill PID`) |
