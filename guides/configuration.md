# Configuration

Each node needs two files:

- its own **node configuration**, which only that machine uses;
- the group's shared **plan**, written once by `dromeus.make_plan` and copied
  unchanged to every node.

Runnable copies are in [`examples/`](../examples/): [`node.yaml`](../examples/node.yaml)
and [`custom-regression-plan.yaml`](../examples/custom-regression-plan.yaml),
generated from the [example task](../examples/custom_training.py).

## Node configuration

```yaml
role: initiator                       # exactly one node; the others: participant
plan_path: /path/to/plan.yaml
axl_bridge_url: http://127.0.0.1:9002 # this machine's AXL bridge, loopback only
output_dir: runs/regression/node-0    # checkpoints, logs and run state
invitation_path: runs/regression/invitation.json
invitation_timeout_seconds: 300       # how long to wait for the invitation, for the group to join, or for the group on resume
join_window_seconds: 900              # initiator only, optional: when joining closes
```

Relative paths are relative to the directory you start the node from, not to the
folder that holds `node.yaml`.

The initiator writes the invitation to `invitation_path`. Copy that file to the
same path on every participant; participants wait up to
`invitation_timeout_seconds` for it. While the group forms, the initiator waits
up to `invitation_timeout_seconds` for each next participant to join, and a
participant that has joined waits as long for the rest, so people can start
their nodes by hand as the invitation reaches them. Set it to `1800` to allow
30 minutes. The AXL bridge must already be running and
connected to the group's peers. On Linux (x86_64, aarch64) and Apple-silicon
macOS, `pip install dromeus` also installs the pinned AXL build as the
`dromeus-axl` command (`dromeus-axl -config axl.json`); elsewhere, build AXL at
the commit the plan names. [AXL setup](axl.md) covers the AXL side.
`dromeus doctor --config node.yaml` checks all of this before you start.

With `join_window_seconds`, the invitation expires that many seconds after
the initiator writes it. Participants refuse an expired invitation, and the
initiator stops with a `FormationError` if the group isn't complete when the window
closes, so a stale invitation can't start a run late. Expiry compares wall clocks
across machines: keep every node's clock NTP-synchronized. Without the setting,
invitations don't expire, and the group must fill as described above and in
[Deadlines](#deadlines).

`output_dir` holds the run's state. Keep it after a failure: restarting the node
with the same configuration resumes the run from there (see
[If a node fails](application-training.md#if-a-node-fails)). Use a new
`output_dir` for a new run.

## Shared plan

Write the plan with `dromeus.make_plan` (see
[training with Dromeus](application-training.md#write-the-shared-plan)). Don't
edit the hashes by hand: change the task and write a new plan. The arguments
map to the plan like this:

| `make_plan` argument | Plan field | Notes |
| --- | --- | --- |
| `run_id` | `run_id` | Use a new ID for every run |
| `num_nodes` | `num_nodes` | 4 to 16; with an odd count, one node sits out each round in turn |
| `num_rounds` | `num_rounds` | |
| `steps_per_round` | `steps_per_round`, `algorithm_config.inner_steps` | Optimizer steps per round |
| `axl_version` | `environment.axl_version` | The AXL build the group pins; defaults to the bundled AXL commit |
| `noloco` | `algorithm_config`, `artifact_codecs` | Updates are compressed by default (`top_k_fraction=0.45`, int8); `None` sends exact values |
| `privacy` | `privacy`, `training.sampling` | Private runs use Poisson sampling |
| `transport` | `transport` | Retry, chunk and window limits for the network |
| `divergence` | `divergence_detection` | Optional warnings |
| `seed` | `peer_scheduler_seed`, `consensus_sketch.seed` | Peer schedule order |

The `training` block records the task's optimizer, batch size, sampling and the
task fingerprint: hashes of the model and loss source, the task's code files,
the batch structure and the description. `environment` records the Dromeus and PyTorch
versions of the machine that wrote the plan; every node must install the same
versions, and a node refuses a plan written for different ones. PyTorch is
matched by release, so `2.13.0` on macOS, `2.13.0+cpu` on Linux and `2.13.0+cu130`
on a CUDA machine can share one group; each node logs its exact build in its
`node_start` event.

### Deadlines

The plan's `transport.transfer_lifetime_seconds` also sets two deadlines:

- A pair must finish swapping its updates within `transfer_lifetime_seconds` or
  `retry_timeout_seconds` × (`max_retries` + 4), whichever is longer, plus
  `retry_timeout_seconds`, or the run fails with `pair round deadline exceeded`.
  For the GPT example's plan that is 176 s.
- While a group forms, each next participant must join within
  `transfer_lifetime_seconds` × `num_nodes` or the node's
  `invitation_timeout_seconds`, whichever is longer, or formation fails with
  `formation control deadline exceeded`. For the GPT example with 8 nodes the
  plan's part is about 23 minutes; for small models it is under 2 minutes, so
  `invitation_timeout_seconds` (300 s by default) decides.

The plan uses manifest version 8, the only version this release accepts.
