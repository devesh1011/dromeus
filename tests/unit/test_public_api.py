"""The names exported from `dromeus` are the public API; change them deliberately."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn

import dromeus
from dromeus import application
from dromeus.application import installed_versions, load_draft
from dromeus.training.versions import torch_release

PUBLIC_API = (
    "ConfigError",
    "ConsensusMeasured",
    "DivergencePolicy",
    "DromeusError",
    "FormationError",
    "LocalData",
    "NoLoCo",
    "Node",
    "NodeReady",
    "NodeStarted",
    "Optimizer",
    "OptimizerRegistration",
    "PlanError",
    "Privacy",
    "PrivacyError",
    "PrivacyLedger",
    "Progress",
    "ResumeStarted",
    "RoundCommitted",
    "RunCompleted",
    "RunError",
    "RunFailed",
    "RunResult",
    "RunResumed",
    "TaskError",
    "TrainingTask",
    "TransportLimits",
    "__version__",
    "check_plan",
    "code_hash",
    "make_plan",
)


def test_exported_names_match_the_public_api() -> None:
    # Adding or removing a name here is an API change: record it in the changelog.
    assert tuple(sorted(dromeus.__all__)) == PUBLIC_API
    for name in PUBLIC_API:
        assert hasattr(dromeus, name), name
    lazy = set(dromeus._EXPORTS)  # pyright: ignore[reportPrivateUsage]
    assert lazy | {"__version__"} == set(PUBLIC_API)


def _task(learning_rate: float = 0.01) -> dromeus.TrainingTask:
    return dromeus.TrainingTask(
        model_init=lambda: nn.Linear(3, 1),
        example_batch=(torch.zeros(2, 3), torch.zeros(2, 1)),
        per_example_loss=lambda model, batch: (model(batch[0]) - batch[1]).square()[
            :, 0
        ],
        optimizer=dromeus.Optimizer.sgd(learning_rate),
        batch_size=4,
    )


def _draft(path: Path, task: dromeus.TrainingTask, **settings: object) -> str:
    values: dict[str, object] = {
        "run_id": "api-test",
        "num_nodes": 4,
        "num_rounds": 3,
        "steps_per_round": 2,
        "axl_version": "1.0.0",
    }
    values.update(settings)
    return dromeus.make_plan(task, path, **values)  # pyright: ignore[reportArgumentType]


def test_make_plan_writes_every_hash_and_check_plan_accepts_same_task(
    tmp_path: Path,
) -> None:
    path = tmp_path / "draft.yaml"
    digest = _draft(path, _task())

    draft = load_draft(path)
    assert len(digest) == 64
    task = _task()
    assert draft.model_definition_hash == (
        hashlib.sha256(task.model_definition.encode()).hexdigest()
    )
    assert "nn.Linear(3, 1)" in task.model_definition
    assert draft.training.sampling == "shuffle"
    assert draft.training.trainable_parameter_names == ("weight", "bias")
    assert (draft.environment.dromeus_version, draft.environment.pytorch_version) == (
        installed_versions()
    )
    assert draft.algorithm_config.inner_steps == 2
    dromeus.check_plan(path, _task())


def test_check_plan_names_what_differs_from_the_task(tmp_path: Path) -> None:
    path = tmp_path / "draft.yaml"
    _draft(path, _task(learning_rate=0.01))

    with pytest.raises(dromeus.PlanError, match="optimizer"):
        dromeus.check_plan(path, _task(learning_rate=0.02))


def test_private_draft_derives_horizon_and_poisson_sampling(tmp_path: Path) -> None:
    path = tmp_path / "draft.yaml"
    _draft(
        path,
        _task(),
        privacy=dromeus.Privacy(max_grad_norm=1.0, noise_multiplier=1.0, delta=1e-5),
        noloco=dromeus.NoLoCo(top_k_fraction=0.25),
    )

    draft = load_draft(path)
    assert draft.privacy is not None
    assert draft.privacy.max_logical_steps == 6
    assert draft.privacy.randomness_profile == "secure"
    assert draft.training.sampling == "poisson"
    assert [codec.codec_id for codec in draft.artifact_codecs] == [
        "topk-bitmap-int8",
        "dense-int8",
    ]


def test_check_plan_refuses_other_installed_versions(tmp_path: Path) -> None:
    path = tmp_path / "draft.yaml"
    _draft(path, _task())
    text = path.read_text().replace(
        f"pytorch_version: {torch_release()}", "pytorch_version: 0.0.1"
    )
    path.write_text(text)

    with pytest.raises(dromeus.PlanError, match="PyTorch 0.0.1"):
        dromeus.check_plan(path, _task())


def test_invalid_settings_raise_public_errors(tmp_path: Path) -> None:
    with pytest.raises(dromeus.PlanError):
        _draft(tmp_path / "draft.yaml", _task(), num_nodes=3)
    with pytest.raises(dromeus.TaskError):
        dromeus.Optimizer.sgd(-1.0).specification(("weight",))
    with pytest.raises(dromeus.ConfigError):
        dromeus.Node.from_file(tmp_path / "missing.yaml")


def test_code_hash_covers_file_bytes(tmp_path: Path) -> None:
    first, second = tmp_path / "a.py", tmp_path / "b.py"
    first.write_text("x = 1\n")
    second.write_text("x = 2\n")

    assert dromeus.code_hash(first) != dromeus.code_hash(second)
    assert dromeus.code_hash(first, second) != dromeus.code_hash(second, first)
    assert len(dromeus.code_hash(application)) == 64


_TASK_MODULE = """
import torch
from torch import nn

import dromeus


def task():
    return dromeus.TrainingTask(
        model_init=lambda: nn.Linear(3, 1),
        example_batch=(torch.zeros(2, 3), torch.zeros(2, 1)),
        per_example_loss=lambda model, batch: (model(batch[0]) - batch[1])[:, 0],
        optimizer=dromeus.Optimizer.sgd(0.01),
        batch_size=4,
    )
"""


def _task_from(directory: Path, name: str) -> dromeus.TrainingTask:
    import importlib.util

    directory.mkdir()
    path = directory / "shared_task.py"
    path.write_text(_TASK_MODULE)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.task()


def test_same_code_in_different_places_has_the_same_fingerprint(
    tmp_path: Path,
) -> None:
    first = _task_from(tmp_path / "node-a", "task_a")
    second = _task_from(tmp_path / "node-b", "task_b")

    assert first.model_definition == second.model_definition
    assert first.loss_definition == second.loss_definition
    assert first.implementation_hash == second.implementation_hash


def test_partial_arguments_are_part_of_the_fingerprint() -> None:
    from functools import partial

    def task_with(width: int) -> dromeus.TrainingTask:
        return dataclasses.replace(_task(), model_init=partial(nn.Linear, 3, width))

    assert task_with(1).model_definition != task_with(2).model_definition


def test_callable_without_readable_source_is_refused() -> None:
    with pytest.raises(dromeus.TaskError, match="source of model_init"):
        dataclasses.replace(_task(), model_init=object)
