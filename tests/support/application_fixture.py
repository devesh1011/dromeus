"""Shared custom application inputs for unit and real AXL integration tests."""

from pathlib import Path

import numpy as np

from dromeus.application import NoLoCo, draft_for_task
from dromeus.manifests.models import (
    DraftRunSpec,
    PrivacyPolicy,
    PrivateOptimizerSpec,
    TaskTrainingSpec,
    TransportLimits,
)
from dromeus.training.task import TrainingTask
from examples.custom_training import task as example_task

FIXTURE_TRANSPORT = TransportLimits(
    max_payload_bytes=8388608,
    max_retries=3,
    retry_timeout_seconds=5.0,
    chunk_size_bytes=4096,
    window_size=2,
    max_message_payload_bytes=2097152,
    max_inflight_bytes=4194304,
)


def application_draft(
    compressed: bool = False,
    task: TrainingTask | None = None,
    participants: int = 4,
    *,
    rounds: int = 3,
    transport: TransportLimits = FIXTURE_TRANSPORT,
) -> DraftRunSpec:
    """A small ordinary draft for `task` (default: the example), four nodes."""
    return draft_for_task(
        task if task is not None else example_task(),
        run_id="run-001",
        num_nodes=participants,
        num_rounds=rounds,
        steps_per_round=3,
        axl_version="1.0.0",
        noloco=NoLoCo(
            alpha=0.4, beta=0.3, gamma=0.2, top_k_fraction=0.5 if compressed else None
        ),
        transport=transport,
        seed=8,
    )


def local_file(path: Path, rank: int = 0) -> Path:
    rng = np.random.default_rng(23 + rank)
    inputs = rng.normal(loc=rank / 2, size=(7 + rank * 3, 3)).astype(np.float32)
    np.savez(path, inputs=inputs, targets=(inputs[:, :1] * 0.3).astype(np.float32))
    return path


def private_draft_values() -> dict[str, object]:
    """Application draft carrying the privacy policy and its Poisson training spec."""
    base = application_draft()
    value: dict[str, object] = dict(base.model_dump(mode="python"))
    value.update(
        privacy=PrivacyPolicy(
            max_grad_norm=1,
            noise_multiplier=1,
            delta=1e-5,
            max_logical_steps=9,
            randomness_profile="reproducible_public_benchmark",
        ),
        training=TaskTrainingSpec(
            optimizer=PrivateOptimizerSpec(
                name="sgd",
                torch_version="2.13.0",
                parameter_names=("weight",),
                learning_rate=0.01,
            ),
            batch_size=2,
            task_definition_hash=base.dataset.definition_hash,
            implementation_hash="b" * 64,
            batch_definition_hash="c" * 64,
            loss_definition_hash="d" * 64,
            record_unit="fixed-token-sequence",
            trainable_parameter_names=("weight",),
        ),
    )
    return value
