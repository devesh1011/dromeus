"""Plan defaults: compressed updates, and transport limits that fit the model."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

import dromeus
from dromeus.application import DEFAULT_TRANSPORT, default_transport, load_draft

MIB = 1024 * 1024


def _task(width: int) -> dromeus.TrainingTask:
    return dromeus.TrainingTask(
        model_init=lambda: nn.Linear(width, width),
        example_batch=(torch.zeros(2, width), torch.zeros(2, width)),
        per_example_loss=lambda model, batch: (
            (model(batch[0]) - batch[1]).square().mean(1)
        ),
        optimizer=dromeus.Optimizer.sgd(learning_rate=0.1),
        batch_size=4,
    )


def test_small_models_keep_the_fixed_defaults() -> None:
    assert default_transport(1 * MIB) == DEFAULT_TRANSPORT


def test_large_models_get_room_for_a_checkpoint_and_an_update() -> None:
    limits = default_transport(44 * MIB)
    assert limits.artifact_size_limit >= 44 * MIB
    assert limits.max_update_bundle_bytes >= 2 * 44 * MIB
    assert limits.artifact_store_capacity_limit >= limits.max_update_bundle_bytes
    assert limits.message_payload_limit == DEFAULT_TRANSPORT.max_payload_bytes
    assert limits.transfer_lifetime_limit > DEFAULT_TRANSPORT.transfer_lifetime_limit


def test_the_plan_sizes_transport_to_the_model(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yaml"
    task = _task(1536)  # 1536 * 1537 float32 parameters: about 9 MiB
    dromeus.make_plan(
        task, plan, run_id="big", num_nodes=4, num_rounds=1, steps_per_round=1
    )
    transport = load_draft(plan).transport
    assert transport.artifact_size_limit >= 1536 * 1537 * 4
    dromeus.check_plan(plan, task)


def test_explicit_limits_too_small_for_the_model_are_refused(tmp_path: Path) -> None:
    with pytest.raises(dromeus.PlanError, match="initial checkpoint"):
        dromeus.make_plan(
            _task(1536),
            tmp_path / "plan.yaml",
            run_id="big",
            num_nodes=4,
            num_rounds=1,
            steps_per_round=1,
            transport=DEFAULT_TRANSPORT,
        )


def test_updates_are_compressed_by_default(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yaml"
    dromeus.make_plan(
        _task(4), plan, run_id="c", num_nodes=4, num_rounds=1, steps_per_round=1
    )
    codecs = {c.artifact_name: c for c in load_draft(plan).artifact_codecs}
    assert codecs["outer_gradient"].codec_id == "topk-bitmap-int8"
    assert codecs["outer_gradient"].top_k_fraction == 0.45
    assert codecs["slow_weights"].codec_id == "dense-int8"


def test_exact_updates_on_request(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yaml"
    dromeus.make_plan(
        _task(4),
        plan,
        run_id="e",
        num_nodes=4,
        num_rounds=1,
        steps_per_round=1,
        noloco=dromeus.NoLoCo(top_k_fraction=None),
    )
    assert {c.codec_id for c in load_draft(plan).artifact_codecs} == {"identity"}
