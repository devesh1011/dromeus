"""One-machine baseline for the GPT example: the same model on every author's books.

A group of `nodes` nodes trains `examples.gpt_training` for `rounds` rounds of
`steps_per_round` steps, each node on one author. This trains the same model,
loss, optimizer and batch size once, on all authors pooled, for the same number
of batches (nodes * rounds * steps_per_round), and scores it on the same public
holdout every nodes * steps_per_round steps: one group round's worth of data.

    python -m examples.gpt_training fetch all data-all
    python -m examples.gpt_pooled_baseline --data data-all \\
        --nodes 8 --rounds 200 --steps-per-round 50 --output baseline.jsonl

Batches are drawn without replacement and reshuffled every epoch, as a node
draws them. Each line of the output is one evaluation: the group round it
matches, steps, records seen, the last training loss, seconds so far and the
holdout metrics, which compare directly with a node's `round_metrics`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

import dromeus
from examples import gpt_training as gpt


def train(
    data: Path,
    *,
    nodes: int,
    rounds: int,
    steps_per_round: int,
    output: Path,
    seed: int = 0,
) -> dict[str, float]:
    """Train the pooled baseline; return the final holdout metrics."""
    os.environ["DROMEUS_GPT_DATA"] = str(data)
    task = gpt.task()
    local = gpt.local_data(data)
    records = torch.stack([local.dataset[i][0] for i in range(len(local.dataset))])  # pyright: ignore[reportArgumentType]
    evaluate = task.compute_metrics
    assert evaluate is not None
    spec = task.optimizer
    assert isinstance(spec, dromeus.Optimizer) and spec.name == "adamw"

    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    model = task.model_init()
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=spec.learning_rate,
        betas=spec.betas,
        eps=spec.eps,
        weight_decay=spec.weight_decay,
    )
    sampler = torch.Generator().manual_seed(seed)
    order, position = torch.randperm(len(records), generator=sampler), 0
    steps_per_eval = nodes * steps_per_round
    started, loss_value = time.perf_counter(), float("nan")
    metrics: dict[str, float] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as log:
        for step in range(1, rounds * steps_per_eval + 1):
            if position + task.batch_size > len(order):
                order, position = torch.randperm(len(records), generator=sampler), 0
            batch = records[order[position : position + task.batch_size]].to(device)
            position += task.batch_size
            loss = task.per_example_loss(model, (batch,)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # pyright: ignore[reportUnknownMemberType]
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]
            if step % steps_per_eval == 0:
                loss_value = float(loss.detach())
                model.eval()
                with torch.no_grad():
                    metrics = dict(evaluate(model))
                model.train()
                entry = {
                    "round": step // steps_per_eval - 1,
                    "steps": step,
                    "records_seen": step * task.batch_size,
                    "loss": loss_value,
                    "seconds": round(time.perf_counter() - started, 1),
                    **metrics,
                }
                log.write(json.dumps(entry) + "\n")
                log.flush()
                print(
                    f"round {entry['round']}: loss {loss_value:.3f}, "
                    f"holdout {metrics['bits_per_byte']:.3f} bits/byte, "
                    f"{entry['seconds']} s",
                    flush=True,
                )
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else ""
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="output of `fetch all`"
    )
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--steps-per-round", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    train(
        args.data,
        nodes=args.nodes,
        rounds=args.rounds,
        steps_per_round=args.steps_per_round,
        output=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
