# Examples

## Small GPT

A byte-level GPT (10.9M parameters) that each node trains on a different
author's Project Gutenberg books, scored on a shared holdout. The
[guide](https://dromeus.mintlify.site/guides/gpt-example) walks through a run.

| File | Purpose |
| --- | --- |
| [`gpt_training.py`](gpt_training.py) | The task, and `fetch` for each node's books. |
| [`gpt_pooled_baseline.py`](gpt_pooled_baseline.py) | The same model trained on one machine on every author's books, for comparison with a group. |

## Custom regression

A complete, runnable task for four or more nodes.

| File | Purpose |
| --- | --- |
| [`custom_training.py`](custom_training.py) | The task: a three-feature network, Huber loss and Adam. `setup()` returns each node's `(task, LocalData)`. |
| [`custom-regression-plan.yaml`](custom-regression-plan.yaml) | The shared plan, written by `dromeus plan` (command below). |
| [`node.yaml`](node.yaml) | One node's configuration. Copy and adapt it for every machine. |

Each node supplies its own NPZ file with float32 `inputs` `[N, 3]` and `targets`
`[N, 1]`. `N` may differ between nodes. Evaluation uses a small fixed synthetic
holdout defined in the example, never a node's records.

Before running:

1. Start an AXL node on each machine (`dromeus-axl -config axl.json`) and connect
   the group's peers.
2. On one machine, write a fresh plan and give the same file to every node:

   ```bash
   uv run dromeus plan examples/custom-regression-plan.yaml \
     --task examples.custom_training:task --run-id custom-regression \
     --num-nodes 4 --num-rounds 20 --steps-per-round 10
   ```

   The committed plan records the Dromeus, PyTorch and AXL versions it was
   written with; each node must have those versions installed.
3. Adapt `node.yaml` per machine: set one node's `role` to `initiator`, the rest to
   `participant`, and deliver the initiator's invitation file to each
   participant's `invitation_path`.

Then on each node, from the repository root:

```bash
DROMEUS_LOCAL_DATA=/absolute/path/to/this-nodes-data.npz \
  uv run dromeus run --config examples/node.yaml \
  --task examples.custom_training:setup
```

The [training guide](../guides/application-training.md) explains the interface
this example uses, and the [configuration guide](../guides/configuration.md) explains
the node configuration and plan.
