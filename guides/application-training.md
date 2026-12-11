# Training with Dromeus

Every node in a group trains the same model on its own records. After each round
of local steps, a node exchanges a NoLoCo update with one scheduled peer over AXL.
In a group with an odd number of nodes, one node sits out each round, in turn, and
applies its update alone. No node ever sends its records anywhere.

You write three things:

1. A **task**: the model, how records form a batch, the per-record loss and the
   optimizer. Every node builds the identical task.
2. A **plan**: the group's shared settings (members, rounds, NoLoCo settings).
   One person writes it from the task, and every node uses the same file.
3. Each node's **local data**: its own records, which never leave the machine.

The [example](../examples/custom_training.py) is a complete regression task in
about 120 lines. Everything below imports only from `dromeus`.

Write your task in your own project folder, with Dromeus installed from PyPI
(`uv pip install "dromeus==0.4.0rc8"`), not inside a checkout of this repository. The
`dromeus` command imports your task module from the folder you run it in. Every
node needs the same task file and the PyTorch release the plan records, which a
fresh PyPI install may not match: install it with `uv pip install "torch==X.Y.Z"`.

## Define the task

```python
import torch
from torch import nn

import dromeus


def build_model() -> nn.Module:
    return nn.Sequential(nn.Linear(3, 7), nn.Tanh(), nn.Linear(7, 1))


def huber_per_example(model, batch):
    inputs, targets = batch
    losses = nn.functional.huber_loss(model(inputs), targets, reduction="none")
    return losses.mean(dim=1)  # one loss per example, shape [B]


def task() -> dromeus.TrainingTask:
    return dromeus.TrainingTask(
        model_init=build_model,
        example_batch=(torch.zeros(2, 3), torch.zeros(2, 1)),  # public, 2+ examples
        per_example_loss=huber_per_example,
        optimizer=dromeus.Optimizer.adam(learning_rate=0.005),
        batch_size=8,
        description="Huber regression: three features, one target",  # optional
    )
```

- Every node must run the same task, so Dromeus fingerprints it for you: the
  source of `model_init` and `per_example_loss`, the files that define your task
  functions, the example batch's structure and dtypes, and the optimizer
  settings. A node whose task differs is refused before it reads any data.
- If your task calls helper code in other files, list those modules or files in
  `code=[...]` so changes to them are caught too.
- `example_batch` is a public or synthetic batch shaped like a real one. Dromeus
  uses its structure, dtypes and shapes, never its values.
- `per_example_loss` computes the forward pass and returns one differentiable loss
  per example. Don't call `backward()` or step an optimizer: Dromeus does both.
- The optimizer is `Optimizer.sgd`, `Optimizer.adam` or `Optimizer.adamw`. For
  any other optimizer, see [private training](private-training.md#register-an-optimizer).
- Optional `compute_metrics(model) -> {name: value}` reports metrics each round.
  It must use public data, never a node's own data.

## Write the shared plan

One person writes the plan once and gives the file to every node:

```python
dromeus.make_plan(
    task(),
    "plan.yaml",
    run_id="regression-2026-11",
    num_nodes=4,
    num_rounds=20,
    steps_per_round=10,
)
```

`make_plan` fills in every hash, plus the Dromeus and PyTorch versions installed
on this machine and the AXL build bundled with Dromeus. Every node must install
those same versions. Where no AXL is bundled, pass `axl_version` naming the AXL
build every node runs. Optional settings:
`noloco=dromeus.NoLoCo(alpha=..., beta=..., gamma=..., top_k_fraction=...)` for the
outer step and update compression, `privacy=dromeus.Privacy(...)` for private
training, `transport=dromeus.TransportLimits(...)` for WAN tuning and
`divergence=dromeus.DivergencePolicy(...)` for [divergence warnings](divergence-monitoring.md).

Updates are compressed by default. Each round, a node sends the largest 45% of
its outer gradient's entries as int8 and keeps the rest as error feedback for
later rounds, and sends its slow weights as int8: about a fifth of the exact
float32 size. To send exact values, pass `noloco=dromeus.NoLoCo(top_k_fraction=None)`.

The same plan, without the optional settings, from the command line:

```bash
dromeus plan plan.yaml --task my_training:task --run-id regression-2026-11 \
  --num-nodes 4 --num-rounds 20 --steps-per-round 10
```

Each node can check the plan before starting:

```python
dromeus.check_plan("plan.yaml", task())  # raises PlanError naming what differs
```

or `dromeus check --plan plan.yaml --task my_training:task`.

## Run each node

Each node has its own [node configuration](configuration.md) naming its AXL bridge,
its role and where to write files. Then:

```python
import asyncio

data = dromeus.LocalData(
    dataset=my_dataset,       # any indexable torch Dataset of example tensors
    dataset_id=my_file_hash,  # names this exact copy of the data
)
node = dromeus.Node.from_file("node.yaml")
result = asyncio.run(node.run(task(), data=data))
print(result.committed_rounds, result.manifest_hash)
```

Or from the command line, with a function that returns `(task, local_data)`:

```bash
dromeus run --config node.yaml --task my_training:setup
```

To see rounds as they happen, pass `on_progress`. It receives each progress
event: `RoundCommitted` carries the round number and its loss. For example, a
tqdm progress bar (tqdm comes with Dromeus):

```python
from tqdm import tqdm

bar = tqdm(unit="round")

def show(event: dromeus.Progress) -> None:
    if isinstance(event, dromeus.NodeStarted):
        bar.reset(total=event.num_rounds)  # the plan's number of rounds
    elif isinstance(event, dromeus.RoundCommitted):
        bar.update(1)
        bar.set_postfix(loss=event.local_loss)

result = asyncio.run(node.run(task(), data=data, on_progress=show))
```

The callback runs on a background thread, one event at a time and in order, and
every event is delivered before `run` returns. `dromeus run` shows the same
events: a bar like this one on a terminal, one line each otherwise.

See the [command-line guide](command-line.md) for `doctor`, `watch` and exit codes.

Before contacting AXL, the node checks the plan against its task and its
installed Dromeus and PyTorch versions. One node is the `initiator`: it writes an
invitation file, which you deliver to every participant at its configured
`invitation_path`. The group forms, trains every round and stops. `run` returns
when the run completes, or raises a `DromeusError` subclass. If a node fails,
restart every node with the same command to continue (see
[If a node fails](#if-a-node-fails)).

Start every node soon after the initiator. The initiator waits up to
`invitation_timeout_seconds` (300 s by default) for each next participant to
join, and a participant that has joined waits as long for the rest; for a large
model the plan may allow longer (see
[Deadlines](configuration.md#deadlines)). To give people time to receive the
invitation and start their nodes, set `invitation_timeout_seconds: 1800` on
every node. If time runs out, the nodes stop with `FormationError: formation
control deadline exceeded`; start them all again.

Keep every machine awake and online until the run completes: one stopped node
stops the whole group. On a Mac, put `caffeinate -i` in front of the command and
keep the lid open.

## What happens in a round

Your optimizer performs `steps_per_round` steps on the node's own batches. Dromeus then
computes NoLoCo's outer gradient from the fast and slow weights, exchanges the
outer gradient and slow weights with this round's peer, and applies the outer
momentum and correction. Each committed round is recorded as a `round_metrics`
evidence record with the training loss and any public evaluation metrics.
Checkpoints are written under the node's `output_dir`.

Nodes can train at different speeds. A node that finishes its local steps first
waits for its peer, for as long as the peer is still running: every node tells
the others it is alive every `retry_timeout_seconds` (5 s by default). A slow
machine makes its rounds slower; it doesn't stop the run. A peer counts as gone
only once nothing at all has arrived from it for the transport's transfer
lifetime (25 s by default, more for large models).

## If a node fails

If any node fails (its process is killed, its machine restarts, or it hits an
error), the run stops on every node: the others notice within a few transport
retries and stop with a `RunError` (`dromeus run` exits with 5). Each node keeps
its last committed round in its `output_dir`, so little is lost.

Every node prints `run failed in round N:` and the reason. A node whose own
round failed gives the reason, such as `pair round deadline exceeded`; the others
name the peer that failed, such as `peer 68288ff2… failed at round 0:
PairCommitError: pair round deadline exceeded`. A pair round fails when the two
nodes don't finish swapping their updates within the deadline the plan's
[transport limits](configuration.md#deadlines) set (176 s for the GPT example's
plan), usually because one of them uploads slowly, such as a home connection on
Wi-Fi.

To continue, restart **every** node with the same command and the same
`node.yaml`:

```bash
dromeus run --config node.yaml --task my_training:setup
```

A node whose `output_dir` holds an unfinished run of the same plan resumes that
run instead of forming a new group, so no invitation is written or read. It
waits up to `invitation_timeout_seconds` for every other member to restart, then
continues after its last committed round. A round that was in progress is kept
if both nodes of its pair had saved it, and trained again otherwise, so each
node loses at most one round. Nodes may resume a round apart and catch up by
themselves. `Node.run` then returns as for an uninterrupted run, and
`committed_rounds` counts every round of the run.

`dromeus watch` shows `resuming run ...: waiting for every member to restart`,
then `group resumed: continuing from round k` and `group formed: manifest ...`.
Before restarting, `dromeus doctor` reports under `resume` what the node will do.

If you send a node's output to a file, such as `> run.log`, the restart replaces
that file. Copy it first, or append with `>> run.log`. The event log in
`output_dir` keeps every attempt either way.

- Every member must restart; a group can't yet continue without the failed node.
  If a member doesn't restart in time, the others stop with a `FormationError`
  naming it, and you can start them again later.
- Keep each node's `output_dir`, AXL key and `node.yaml`. The group is fixed by
  AXL public key, so a node with a new key can't rejoin.
- Messages still queued in AXL from the stopped run are ignored.
- A node refuses to start, with a `ConfigError` (exit code 3), when its
  `output_dir` holds a completed run, a run of another plan, or a private run.
  To train again, use a new `output_dir`, and a new `run_id` for a new plan.
- [Private runs](private-training.md#state-and-failures) can't be resumed.
- After a resume, the [divergence detector](divergence-monitoring.md) starts
  again from warm-up. Each restart appends to the same event log, so a round
  trained again appears there twice.

## Errors

Every failure Dromeus raises on purpose is a `dromeus.DromeusError`:

| Error | Meaning |
| --- | --- |
| `ConfigError` | The node configuration or a local setting is invalid |
| `TaskError` | The task's model, batches, loss or optimizer is not admissible |
| `PlanError` | The plan is malformed or doesn't match this task or machine |
| `PrivacyError` | A privacy policy, ledger or budget check failed |
| `FormationError` | The group couldn't form: invitation, membership or readiness |
| `RunError` | The run failed after formation: peers, transport or rounds |

The first four are also `ValueError`; the last two are also `RuntimeError`.

## Limits

- Model parameters must be dense float32. Represent a scalar parameter as shape
  `[1]`. Integer buffers stay local and are checkpointed.
- Every node weighs equally, whatever its number of records.
- Membership is fixed: if one node fails, the run stops until every node is
  restarted ([If a node fails](#if-a-node-fails)). Nothing restarts nodes for
  you, and the group can't continue without the failed node.
- Batches are trees (tuples, lists, string-keyed dicts) of tensors with records on
  axis 0 and fixed trailing shapes. Pad sequences to a declared length.

For token data, frozen weights and the exact model checks, see the
[task reference](model-independent-training.md).
