# Changelog

From 0.4.0, the names exported from `dromeus` are the public API. They change
only in a minor release, with an entry here. Everything else (modules under
`dromeus.*`, the event log format, the command-line output) may change in any
release. Until 0.4.0 itself, pre-releases may still change the public API.

Releases before 0.4.0 were research milestones (M1 to M3), kept at their tags
`v0.1.0`, `v0.2.0` and `v0.3.0`. They have no entries here, and 0.4.0 doesn't read
their formats.

## 0.4.0rc8 (2026-12-11)

### Changed

- While a group forms, the initiator waits up to its `invitation_timeout_seconds`
  for each next participant to join, and a joined participant waits as long for
  the rest. Before, both waited only `transfer_lifetime_seconds` × `num_nodes`,
  under 2 minutes for a small model's plan, so an initiator often stopped before
  people had received the invitation and started their nodes.

### Fixed

- Every node now prints `run failed in round N:` when the run fails. A node
  stopped by a peer's failure printed only the peer's error on stderr, so its
  log didn't show that the run had ended; it now logs a `run_failed` record
  naming the peer and the reason, which `dromeus run` and `dromeus watch` print.
- `dromeus run` stops cleanly on SIGTERM (`kill PID`), as it does on Ctrl-C:
  the node saves its state, logs a `run_failed` record ("node stopped before the
  run completed"), prints `dromeus: terminated` and exits with the new exit code
  143. Before, SIGTERM ended the process at once with no record, and
  `dromeus watch` could only say the node stopped without logging a result.
  Ctrl-C now logs the same record.
- `dromeus doctor` no longer creates `output_dir/run-store/checkpoints`: its
  resume check only reads. The run store's directories are created when a run
  first writes to them.

## 0.4.0rc7 (2026-12-10)

### Fixed

- A node behind a slow uplink, such as a home connection, no longer stops the
  run with `AXL send failed`. AXL answers a send only after it has written the
  whole message to the peer, but each send had a fixed 5-second limit, so a
  1 MiB chunk that took longer counted as failed, and its retries sent the
  chunk again over the same busy link. A send now also gets the time to upload
  its message at 32 KiB/s (about 37 seconds for a 1 MiB chunk). Checks for new
  messages keep the 5-second limit.

## 0.4.0rc6 (2026-12-08)

### Added

- `Node.run(..., on_progress=callback)`: the callback receives each progress
  event while the node runs, so a script can show rounds as they happen, for
  example as a tqdm bar. The event types are now public: `Progress`,
  `NodeStarted`, `NodeReady`, `ResumeStarted`, `RunResumed`, `RoundCommitted`
  (with the round's loss and metrics), `ConsensusMeasured`, `RunCompleted` and
  `RunFailed`. They are the events `dromeus watch` shows.
- `examples/gpt_pooled_baseline.py`: trains the GPT example's model on one
  machine on every author's books, for as many batches as a group trains, and
  scores it on the same holdout once per group round, so a group's scores can be
  compared with a model that saw all the text in one place.
- `RunResult.events_dropped`: how many records the node dropped from its event
  log because the log could not keep up. Those records are also missing from
  `dromeus watch` and `on_progress`. `dromeus run` prints a warning when it is
  not zero.

### Changed

- Plan format 8: the plan fields `expected_participant_count`, `round_count`
  and `local_steps` are now `num_nodes`, `num_rounds` and `steps_per_round`,
  the names `make_plan` and `dromeus plan` already use. A plan written by an
  earlier release is rejected with one message; write it again with this
  release. A run started by an earlier release can't be resumed.
- `dromeus run` shows progress as it happens instead of only the final line. On
  a terminal, `run` and `dromeus watch` show one progress bar for the rounds,
  with the latest loss and consensus distance, and print other events (the
  group forming, a resume, the result) as lines above it. When output goes to a
  file, both print one line per event, as `watch` did before.
- New dependency: `tqdm`, for that progress bar. Only the command line uses it.
- `NodeStarted` carries `num_rounds`, the plan's round count, and the node's
  `node_start` event records it.
- Errors about the plan say "plan" instead of "draft". An invalid plan file is
  named and each bad field listed once (`invalid plan plan.yaml: steps_per_round:
  Field required`), instead of a full validation report that repeated the
  file's contents for every field.
- A stopping node waits up to 2 seconds, instead of 0.2, for its event log to
  take the records still queued, so a slow disk no longer loses the last ones,
  `node_complete` among them.
- The event log's lifecycle records have one model each, which the node writes
  and `dromeus watch` and `on_progress` read back. `formation_started`,
  `formation_completed` and `resume_started` name the logging node `node_id`
  instead of `peer_id`, as the other records do. A record that does not match
  its model, such as one written by an earlier release, is skipped.
- If one part of a node fails to shut down, the node still shuts down the rest
  and logs `cleanup_failed` with the part and the error. Before, the error was
  dropped. A cancellation that arrives while the node shuts down is raised once
  it has finished, instead of being discarded.

## 0.4.0rc5 (2026-12-07)

### Changed

- NoLoCo updates are compressed by default: `NoLoCo.top_k_fraction` is now 0.45,
  so each round sends the outer gradient's largest 45% of entries as int8 (the
  rest carried over as error feedback) and slow weights as int8, about a fifth
  of the exact size. Pass `NoLoCo(top_k_fraction=None)` for exact float32
  updates. Plans written by `dromeus plan` are compressed too.

### Fixed

- Plans for models larger than 3 MiB of state (about 790k float32 parameters)
  can now run. The default transport limits capped every artifact
  at 8 MiB, so the initiator could not send the initial checkpoint and formation
  failed with "could not deliver the initial checkpoint". Without `transport`,
  `make_plan` and `dromeus plan` now size the limits to the model; explicit
  `TransportLimits` too small for the model are refused when the plan is written.
- Models on Apple's MPS device can be planned and trained. The model check read
  MPS buffer handles as memory addresses and refused every model as
  "overlapping model state".
- A failed initial checkpoint delivery now names its cause.
- Formation no longer stalls in larger groups on slow links. While the
  initiator sent the initial checkpoint to each participant in turn, it read no
  control messages; participants that already had the checkpoint kept resending
  READY, filled the control queue, and stopped the initiator's receiver, so the
  acknowledgments for the checkpoints still in flight never arrived. An 8-node
  group across three regions and two home connections failed to form this way.
- Groups spanning regions can form and train with the default transport limits.
  Transfers sent 64 KiB chunks two at a time, about 120 KB/s between Mumbai and
  N. Virginia, so a 44 MB initial checkpoint ran out of transfer lifetime
  halfway. Default chunks are now 1 MiB, four in flight (about 1.4 MB/s on the
  same link).
- A slow node no longer stops the run. A node waited for its peer to finish
  training only as long as an update transfer may take, then failed with "pair
  round deadline exceeded", so a machine whose local steps took longer than
  that (25 s with the default limits) failed every run it joined. Nodes now
  send a small `HEARTBEAT` to every other member every `retry_timeout_seconds`,
  and a waiting node keeps waiting while its peer's heartbeats arrive. A peer
  that sends nothing for the transfer lifetime still fails the round.

### Added

- `examples/gpt_training.py`: a 10.9M-parameter byte-level GPT trained on
  Project Gutenberg books, one author per node, scored on a shared public
  holdout of every author. Runs on CUDA, MPS or the CPU.

## 0.4.0rc4 (2026-12-01)

### Added

- A run stopped by one node's failure can now finish. Restart every node with
  the same command (`dromeus run` or `Node.run` with the same `node.yaml`): a
  node whose `output_dir` holds an unfinished run of the same plan resumes it
  from its last committed round instead of forming a new group, and loses at
  most one round. Each node waits up to `invitation_timeout_seconds` for the
  others to restart. Private runs can't be resumed. See "If a node fails" in
  the training guide.
- `dromeus watch` shows a resume and keeps following a node restarted after a
  failure; its exit code reflects the latest start.
- `dromeus doctor` has a `resume` check: whether the node starts a new run or
  resumes one, or why it can't start.

### Changed

- A node whose `output_dir` holds a completed run, a run of another plan or a
  private run stops with a `ConfigError` (exit code 3) before contacting AXL.
  Use a new `output_dir` for a new run.
- `RunResult.committed_rounds` is the run's round count, including rounds
  committed before a resume.

### Changed (breaking)

- Wire protocol: every message carries the sender's restart count
  (`sender_incarnation`), and there is a new RESUME message. Nodes on
  0.4.0rc3 and 0.4.0rc4 can't form a group together; a plan already pins one
  Dromeus version.
- Run stores written by 0.4.0rc3 or earlier are refused.

## 0.4.0rc3 (2026-12-01)

### Changed (breaking)

The words for deploying a group now match the library's. Old names are not
kept. Manifests and the wire protocol are unchanged.

- The shared draft is now the shared plan: `dromeus draft` → `dromeus plan`;
  `dromeus check --draft` → `--plan`; `make_draft` → `make_plan`;
  `check_draft` → `check_plan`; `DraftError` → `PlanError`. `doctor` reports
  the check as `plan`.
- Node configuration: `draft_path` → `plan_path`; `run_root` → `output_dir`;
  `enrollment_window_seconds` → `join_window_seconds`. `dromeus watch
  --run-root` → `--output-dir`.
- `bootstrap_uri` is removed from the node configuration and the invitation
  file. The invitation's run ID and plan hash already identify the run.
  Remove the line from existing `node.yaml` files; invitations written by
  0.4.0rc2 are refused.

## 0.4.0rc2 (2026-12-01)

### Changed (breaking)

Public names now use the words ML users already know. Old names are not kept.
Draft files and the wire protocol are unchanged.

- `TrainingTask`: `model_factory` → `model_init`; `loss_per_record` →
  `per_example_loss`; `public_evaluate` → `compute_metrics`; `schedule` →
  `lr_schedule`; `record_unit` → `privacy_unit`.
- `TrainingTask(batch_adapter=TensorBatchAdapter(example=..., definition=...))`
  → `TrainingTask(example_batch=..., collate_fn=...)`; `collate_fn` is optional.
  `TensorBatchAdapter` is no longer exported, and the batch is identified by its
  tensor structure, dtypes and shapes alone.
- `LocalData`: `data_identity` → `dataset_id`; `ledger` → `privacy_ledger`;
  `physical_batch_size` → `micro_batch_size`; `research_seed` → `seed`.
- `TrainingTask` no longer takes `model_definition`, `task_definition`,
  `loss_definition` or `implementation_hash`. Dromeus fingerprints the task
  itself: the source of `model_init` and `per_example_loss`, the files defining
  the task's callables, the example batch structure and the optimizer. New
  optional `description` (free text; nodes must agree) and `code` (extra modules
  or files to include). `dromeus.code_hash` stays, for optimizer registrations.
- `Node.run(task, local=...)` → `Node.run(task, data=...)`.
- `make_draft`: `participants` → `num_nodes`; `rounds` → `num_rounds`;
  `local_steps` → `steps_per_round`. `dromeus draft` flags follow:
  `--num-nodes`, `--num-rounds`, `--steps-per-round`.

### Added

- Groups of any size from 4 to 16, odd or even. In an odd group, one node sits
  out each round: it trains and applies its NoLoCo outer step alone, with no
  exchange. Nodes take turns, so over any N rounds each sits out once. Even
  groups train exactly as before. `dromeus watch` shows such a round as
  `sat out`, and its `round_metrics` event has no `peer_id`.

### Fixed

- A node no longer fails a round when a peer's next-round update arrives while
  it is still receiving the current one; the update waits until its round.
- Nodes reuse their HTTP connections to the local AXL bridge. Opening one per
  call made several nodes on one machine exhaust its local ports (tens of
  thousands of sockets in TIME_WAIT), after which every send and receive failed:
  formation lost messages or stalled, and end-of-run topology snapshots failed.
- An idle node no longer polls AXL flat out (about 7,700 calls a second, most of
  a CPU core). It polls without pausing while messages are flowing, and pauses
  of up to 20 ms after 50 ms without one. Round trips while exchanging are
  unchanged (6.4 ms locally); the first message after a quiet spell may wait up
  to 20 ms longer.
- A timed-out call to the AXL bridge is reported and retried instead of being
  taken as "no message" (which could drop a message) or crashing the node.
- Group formation resends each handshake message until it is answered, so one
  lost message no longer stalls or fails formation.

## 0.4.0rc1 (2026-11-20)

The first release meant for use outside the project: a library with a small
command line, installable from PyPI, with a bundled AXL node.

### Added

- Public library API exported from `dromeus`: `TrainingTask`, `make_draft`,
  `check_draft`, `Node`, `LocalData`, the optimizer, privacy, NoLoCo, transport
  and divergence settings, and the `DromeusError` hierarchy (`ConfigError`,
  `TaskError`, `DraftError`, `PrivacyError`, `FormationError`, `RunError`).
- Command line: `dromeus draft`, `check`, `doctor`, `run` and `watch`, with
  documented exit codes.
- `dromeus doctor` checks a node before it starts: configuration, draft, task,
  AXL build, the AXL bridge, its key, peer links, and the clock.
- `dromeus watch` follows a node's rounds, loss and consensus distance live.
- The pinned AXL node is installed with Dromeus on Linux (x86_64, aarch64) and
  Apple-silicon macOS, as the `dromeus-axl` package and command. Drafts record its
  build, and `doctor` warns when a draft names another.
- `enrollment_window_seconds`: invitations expire, and the initiator stops if the
  group isn't complete in time.
- Python 3.11, 3.13 and 3.14 support, alongside 3.12.
- A four-node quickstart on one machine (`guides/quickstart.md`), run as written
  by the test suite, and an AXL setup guide (`guides/axl.md`).

### Changed

- Training is defined by a task (model, batches, per-record loss, optimizer) and
  a shared draft, with manifest version 7 the only accepted format.
- Drafts pin PyTorch by release, not build: `2.13.0`, `2.13.0+cpu` and
  `2.13.0+cu130` nodes can train together. Each node logs its exact build.

### Fixed

- A node that committed every round no longer fails when its end-of-run AXL
  topology snapshot can't be taken; the failure is logged as
  `topology_snapshot_failed`.
- `dromeus watch` no longer waits forever for a node that stopped without logging
  a result. A running node holds `run_root/node.lock`, which also keeps two nodes
  from sharing one run root.
- Participants wait for a completely copied invitation file instead of failing
  on a partial one.
- A malformed draft is an input error (exit 3), not an unexpected one.

### Removed

- D-PSGD and the legacy codec paths. NoLoCo is the only algorithm.
