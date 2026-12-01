# Task reference

Details of `dromeus.TrainingTask` beyond [training with Dromeus](application-training.md):
batches, losses, model checks, token data and trust.

## Fields

| Field | Meaning |
| --- | --- |
| `model_init` | Builds the model. Must create only public initial state. |
| `example_batch` | A public or synthetic batch of at least two examples; its structure, dtypes and shapes describe every batch |
| `per_example_loss` | `(model, batch) -> Tensor[B]`, one differentiable loss per example |
| `optimizer` | `Optimizer.sgd/adam/adamw(...)` or an `OptimizerRegistration` |
| `batch_size` | Examples per training batch (the expected size under Poisson sampling) |
| `collate_fn` | Optional; turns sampled examples into a batch (default: stack tensors) |
| `privacy_unit` | What one example is for privacy, for example `"example"` or `"fixed_token_sequence"` |
| `lr_schedule` | `"constant"` or `"linear_decay"` learning rate |
| `initialization` | `"public_untrained"` or `"public_pretrained"` |
| `compute_metrics` | Optional `(model) -> {name: value}` on public data only |
| `description` | Optional text for people; part of the fingerprint, so nodes must agree |
| `code` | Optional extra modules or files the task depends on, added to the fingerprint |

## Batches

`example_batch` may be a dictionary, tuple or list of dense tensors with examples
on axis 0, including integer token IDs and boolean masks. Shapes after the example
axis are fixed; pad sequences to a declared public length. It describes the
structure without touching any node's data. A custom `collate_fn` must keep each
example intact and must not compute statistics across examples. Constants that
aren't per record belong in the model or task code, not in the batch.

## Losses

Return a differentiable float tensor of shape `[B]`, one value per record. Don't
call `backward()` or step an optimizer inside the callback. Don't mix records,
read other records, keep raw activations across steps or publish raw losses.

## Token records

Language-model tasks fit the same interface: store fixed-length integer token
records, pad to a declared public length, and freeze the tokenizer vocabulary and
sequence boundaries before training. A per-sequence privacy statement does not
automatically protect a whole document or person; repeated or overlapping chunks
need composition.

## Model checks

Before any record is read, Dromeus checks the model on the public `example_batch`:

- Supported: custom containers of compatible operations, shared (tied) parameters,
  declared frozen parameters and immutable public buffers.
- Each tied parameter is exchanged once. Frozen weights and public buffers are not
  exchanged; they are verified locally. Consensus for a partially frozen model
  measures trainable parameters only.
- Rejected, with the module path and the missing capability: BatchNorm,
  cross-record losses, unsafe trainable-layer buffers, uncontrolled model
  randomness, unbounded streams and changing record populations. There is no
  silent layer replacement or non-private fallback.

The private profile uses pinned Opacus hooks, dense float32 parameters, flat
clipping and deterministic task execution, and checks the example batch against
independent per-record autograd. This is evidence for that profile, not a proof
that arbitrary Python has no data-dependent side effects.

An empty Poisson draw still performs one noise-only update. Physical microbatches
(`LocalData.micro_batch_size`) do not add accounting steps.

## Checkpoints and exports

Local checkpoints contain optimizer, sampler and accountant state and must not be
published. Model-only exports keep the permitted model state, including aliases
and declared public constants, so they load into the same architecture. Secure
private runs cannot resume after a crash.

## Trust and identity

The fingerprint covers source files, not run-time values: settings read from
environment variables or config files, or captured in a closure, are not part
of it. Keep such values identical on every node, or put them in the code.

The task fingerprint shows that peers run identical files; it does not
attest code remotely or sandbox a malicious local process. Install and inspect the
task code and its dependencies on every node. Dromeus never imports code named by
a peer's draft. Public initialization, public evaluation and no extra releases of
private data remain part of the privacy contract.
