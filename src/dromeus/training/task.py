"""Application-owned task semantics shared by ordinary and private training.

Callbacks are trusted application code. They may construct the forward/loss
computation, but private execution owns sampling, backward and optimizer steps.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast

import torch
from torch import nn

from dromeus.errors import TaskError
from dromeus.manifests.canonical import file_sha256
from dromeus.manifests.models import (
    AccountedInitializationProvenance,
    GradientBackend,
    PrivateOptimizerSpec,
    TaskTrainingSpec,
)
from dromeus.training.optimizer_factory import OptimizerRegistration
from dromeus.training.versions import torch_release

Batch = Any
CollateRecords = Callable[[Sequence[Any]], Batch]
RecordLoss = Callable[[nn.Module, Batch], torch.Tensor]
Initialization = Literal[
    "public_untrained", "public_pretrained", "accounted_private_pretrained"
]


def _collate_tensors(records: Sequence[Any]) -> Batch:
    """Stack tensor records without changing tuple/list semantics."""
    first = records[0]
    if isinstance(first, torch.Tensor):
        if not all(isinstance(item, torch.Tensor) for item in records):
            raise TaskError("record tensor structure changed")
        return torch.stack(cast(list[torch.Tensor], list(records)))
    if type(first) is dict:
        keys = tuple(cast(dict[str, Any], first))
        if not all(type(item) is dict and tuple(item) == keys for item in records):
            raise TaskError("record mapping structure changed")
        return {key: _collate_tensors([item[key] for item in records]) for key in keys}
    if type(first) in (tuple, list):
        count = len(first)
        if not all(
            type(item) is type(first) and len(item) == count for item in records
        ):
            raise TaskError("record sequence structure changed")
        values = [_collate_tensors([item[i] for item in records]) for i in range(count)]
        return tuple(values) if type(first) is tuple else values
    raise TaskError("records must be tensor trees; constants need a task adapter")


def _map_tensors(
    value: Batch, operation: Callable[[torch.Tensor], torch.Tensor]
) -> Batch:
    if isinstance(value, torch.Tensor):
        return operation(value)
    if type(value) is dict:
        return {
            k: _map_tensors(v, operation)
            for k, v in cast(dict[str, Any], value).items()
        }
    mapped = [_map_tensors(item, operation) for item in value]
    return tuple(mapped) if type(value) is tuple else mapped


def _batch_tensors(value: Batch, *, path: str = "batch") -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            raise TaskError(f"{path}: tensor requires record axis 0")
        if value.layout != torch.strided or value.is_complex():
            raise TaskError(f"{path}: dense real tensors required")
        if not torch.isfinite(value).all():
            raise TaskError(f"{path}: nonfinite batch tensor")
        return [value]
    if type(value) is dict:
        mapping = cast(dict[Any, Any], value)
        if not mapping or not all(type(k) is str for k in mapping):
            raise TaskError(f"{path}: nonempty string-keyed mapping required")
        leaves: list[torch.Tensor] = []
        for key, item in mapping.items():
            leaves.extend(_batch_tensors(item, path=f"{path}.{key}"))
        return leaves
    if type(value) in (tuple, list) and len(value):
        leaves = []
        for index, item in enumerate(value):
            leaves.extend(_batch_tensors(item, path=f"{path}[{index}]"))
        return leaves
    raise TaskError(
        f"{path}: only tensor trees supported; declare constants in task code"
    )


def _schema(value: Batch) -> Any:
    if isinstance(value, torch.Tensor):
        return ("tensor", str(value.dtype), tuple(value.shape[1:]))
    if type(value) is dict:
        return (
            "dict",
            tuple((k, _schema(v)) for k, v in cast(dict[str, Any], value).items()),
        )
    return (type(value).__name__, tuple(_schema(item) for item in value))


@dataclass(frozen=True)
class TensorBatchAdapter:
    """Fixed trailing shapes and record axis 0 for nested tensor batches.

    ``example`` is an explicitly public/synthetic batch of at least two records.
    It describes empty batches without touching the protected dataset. Collation
    must preserve each selected record and may not use cross-record statistics.
    Scalars and non-batched constants belong in trusted task code for this profile.
    """

    example: Batch
    collate_fn: CollateRecords = _collate_tensors
    _schema: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        tensors = _batch_tensors(self.example)
        count = len(tensors[0])
        if count < 2 or any(len(tensor) != count for tensor in tensors):
            raise TaskError(
                "public batch fixture requires at least two aligned records"
            )
        copied = _map_tensors(self.example, lambda t: t.detach().clone())
        object.__setattr__(self, "example", copied)
        object.__setattr__(self, "_schema", _schema(copied))

    @property
    def definition_hash(self) -> str:
        """Bind tensor structure, dtypes and trailing shapes, never example values."""
        payload = json.dumps(
            {"schema": self._schema},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def size(self, batch: Batch) -> int:
        tensors = _batch_tensors(batch)
        if _schema(batch) != self._schema:
            raise TaskError("batch structure, dtype or trailing shape changed")
        count = len(tensors[0])
        if any(len(tensor) != count for tensor in tensors):
            raise TaskError("batch tensors disagree on record axis")
        return count

    def collate(self, records: Sequence[Any]) -> Batch:
        batch = self.collate_fn(records) if records else self.empty()
        if self.size(batch) != len(records):
            raise TaskError("collation changed the sampled record count")
        return batch

    def to_device(self, batch: Batch, device: torch.device | str) -> Batch:
        self.size(batch)
        return _map_tensors(batch, lambda t: t.to(device))

    def slice(self, batch: Batch, start: int, end: int) -> Batch:
        count = self.size(batch)
        if not 0 <= start <= end <= count:
            raise TaskError("invalid physical batch record range")
        return _map_tensors(batch, lambda t: t[start:end])

    def empty(self) -> Batch:
        return _map_tensors(self.example, lambda t: t[:0].detach().clone())


def validate_record_losses(losses: object, count: int) -> torch.Tensor:
    """Check the application returns one finite differentiable loss per record."""
    if (
        not isinstance(losses, torch.Tensor)
        or losses.shape != (count,)
        or not losses.is_floating_point()
        or not torch.isfinite(losses).all()
        or (count > 0 and not losses.requires_grad)
    ):
        raise TaskError(
            "task loss requires finite differentiable per-record values [B]"
        )
    return losses


@dataclass(frozen=True)
class AccountedInitializationEvidence:
    """Locally verified ancestry at the trusted application boundary.

    ``verify_parent`` must verify the bound parent audit and every accounting
    authority, including unchanged local lineage prefixes, and return True.
    Core code verifies the actual factory tensors against the bound model file;
    it cannot interpret application-specific audit formats or attest callbacks.
    This admits weights only, never optimizer, RNG or checkpoint restoration.
    """

    provenance: AccountedInitializationProvenance
    model_path: Path
    verify_parent: Callable[[AccountedInitializationProvenance], bool]

    def verify_source(self) -> None:
        if self.verify_parent(self.provenance) is not True:
            raise TaskError("accounted initialization ancestry was not verified")
        if (
            not self.model_path.is_file()
            or self.model_path.is_symlink()
            or file_sha256(self.model_path) != self.provenance.parent_model_sha256
        ):
            raise TaskError("accounted initialization model source differs")

    def verify_model(self, model: nn.Module) -> None:
        from dromeus.training.private_model import registered_model_state

        safe_open: Any = importlib.import_module("safetensors").safe_open
        if file_sha256(self.model_path) != self.provenance.parent_model_sha256:
            raise TaskError(
                "accounted initialization source changed during preparation"
            )

        def equal_chunks(actual: torch.Tensor, expected: torch.Tensor) -> bool:
            # Bound device-to-host copies, including noncontiguous parameters.
            if actual.numel() <= 262144:
                value = actual.detach().cpu()
                return bool(torch.isfinite(value).all()) and torch.equal(
                    value, expected
                )
            width = actual.numel() // actual.shape[0]
            rows = max(1, 262144 // width)
            for start in range(0, actual.shape[0], rows):
                left, right = (
                    actual[start : start + rows],
                    expected[start : start + rows],
                )
                if left.numel() > 262144:
                    left, right = left.squeeze(0), right.squeeze(0)
                if not equal_chunks(left, right):
                    return False
            return True

        state = registered_model_state(model)
        with safe_open(self.model_path, framework="pt", device="cpu") as source:
            if set(source.keys()) != set(state):
                raise TaskError("accounted initialization tensor inventory differs")
            for name, actual in state.items():
                expected = cast(torch.Tensor, source.get_tensor(name))
                if (
                    actual.dtype != expected.dtype
                    or actual.shape != expected.shape
                    or not equal_chunks(actual, expected)
                ):
                    raise TaskError("accounted initialization model tensors differ")
        # Detect source replacement or mutation during the factory invocation.
        if file_sha256(self.model_path) != self.provenance.parent_model_sha256:
            raise TaskError(
                "accounted initialization source changed during preparation"
            )


@dataclass(frozen=True)
class Optimizer:
    """A built-in PyTorch optimizer, identical on every node.

    Build one with `Optimizer.sgd`, `Optimizer.adam` or `Optimizer.adamw`. For any
    other optimizer, pass an `OptimizerRegistration` to `TrainingTask` instead.
    """

    name: Literal["sgd", "adam", "adamw"]
    learning_rate: float
    weight_decay: float = 0.0
    momentum: float = 0.0
    dampening: float = 0.0
    nesterov: bool = False
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    @classmethod
    def sgd(
        cls,
        learning_rate: float,
        *,
        momentum: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        return cls(
            "sgd",
            learning_rate,
            weight_decay=weight_decay,
            momentum=momentum,
            dampening=dampening,
            nesterov=nesterov,
        )

    @classmethod
    def adam(
        cls,
        learning_rate: float,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> Optimizer:
        return cls("adam", learning_rate, weight_decay, betas=betas, eps=eps)

    @classmethod
    def adamw(
        cls,
        learning_rate: float,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> Optimizer:
        return cls("adamw", learning_rate, weight_decay, betas=betas, eps=eps)

    def specification(self, parameter_names: tuple[str, ...]) -> PrivateOptimizerSpec:
        """Bind this optimizer to the model's trainable parameters and Torch."""
        try:
            return PrivateOptimizerSpec(
                name=self.name,
                torch_version=torch_release(),
                parameter_names=parameter_names,
                learning_rate=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=self.momentum,
                dampening=self.dampening,
                nesterov=self.nesterov,
                betas=self.betas,
                numerical_epsilon=self.eps,
            )
        except ValueError as error:
            raise TaskError(f"invalid {self.name} optimizer: {error}") from error


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _source_of(value: object, role: str) -> tuple[str, Path]:
    """The source text identifying a task callable, and the file defining it.

    A `functools.partial` contributes its arguments' reprs as well; a callable
    object is identified by its class.
    """
    suffix = ""
    while isinstance(value, functools.partial):
        partial = cast("functools.partial[object]", value)
        suffix += f"\n# partial {partial.args!r} {sorted(partial.keywords.items())!r}"
        value = partial.func
    if inspect.ismethod(value):
        value = value.__func__
    if callable(value):
        value = inspect.unwrap(value)
    if not (inspect.isfunction(value) or inspect.isclass(value)):
        value = type(value)
    source, path = "", None
    try:
        source = inspect.getsource(cast(Any, value))
        path = inspect.getsourcefile(cast(Any, value))
    except (OSError, TypeError):
        pass
    if path is None or not Path(path).is_file():
        raise TaskError(
            f"cannot read the source of {role}; define it in a Python file"
        )
    return textwrap.dedent(source) + suffix, Path(path)


def _module_file(item: ModuleType | Path) -> Path:
    if isinstance(item, Path):
        path = item
    else:
        source = inspect.getsourcefile(item)
        if source is None:
            raise TaskError(f"module has no source file: {item.__name__}")
        path = Path(source)
    if not path.is_file():
        raise TaskError(f"task code file not found: {path}")
    return path


def _files_hash(files: set[Path]) -> str:
    """Hash file contents, independent of their paths and order."""
    digests = sorted(file_sha256(path) for path in files)
    return _text_hash("\n".join(digests))


@dataclass(frozen=True, kw_only=True)
class TrainingTask:
    """What every node trains: the model, batches, loss and optimizer.

    Every node builds an identical task. It holds shared definitions only; each
    node's own data is passed separately when the node runs. The callbacks are
    trusted code: they compute the forward pass and per-example loss, while
    Dromeus owns sampling, backward and optimizer steps.

    - `model_init` builds a fresh model.
    - `example_batch` is a public or synthetic batch of at least two examples,
      shaped like a real batch; its values are never used for training.
    - `per_example_loss(model, batch)` returns one loss per example, shape `[B]`.
    - `collate_fn` turns sampled examples into a batch (default: stack tensors).
    - `compute_metrics(model)` evaluates on public data only.
    - `privacy_unit` names what one example is, for private runs.
    - `description` is free text for people; nodes must agree on it.
    - `code` lists extra modules or files the task depends on.

    Every node must refuse a task that differs from the draft, so Dromeus
    fingerprints the task itself: the source of `model_init` and
    `per_example_loss`, the files that define every callable above plus `code`,
    the example batch's structure and dtypes, and the optimizer settings. Helper
    code in other files is covered only when listed in `code`.
    """

    model_init: Callable[[], nn.Module]
    example_batch: Batch
    per_example_loss: RecordLoss
    optimizer: Optimizer | OptimizerRegistration
    batch_size: int
    collate_fn: CollateRecords | None = None
    privacy_unit: str = "example"
    lr_schedule: Literal["constant", "linear_decay"] = "constant"
    initialization: Literal["public_untrained", "public_pretrained"] = (
        "public_untrained"
    )
    compute_metrics: Callable[[nn.Module], Mapping[str, float]] | None = None
    initialization_evidence: AccountedInitializationEvidence | None = None
    gradient_backend: GradientBackend = "opacus_hooks"
    description: str = ""
    code: Sequence[ModuleType | Path] = ()
    # Computed from the fields above; the draft binds them.
    batch_adapter: TensorBatchAdapter = field(init=False, repr=False, compare=False)
    model_definition: str = field(init=False, repr=False, compare=False)
    loss_definition: str = field(init=False, repr=False, compare=False)
    implementation_hash: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.privacy_unit.strip():
            raise TaskError("privacy unit is required")
        object.__setattr__(self, "code", tuple(self.code))
        model_source, model_file = _source_of(self.model_init, "model_init")
        loss_source, loss_file = _source_of(self.per_example_loss, "per_example_loss")
        files = {model_file, loss_file}
        for role, value in (
            ("collate_fn", self.collate_fn),
            ("compute_metrics", self.compute_metrics),
        ):
            if value is not None:
                files.add(_source_of(value, role)[1])
        for item in self.code:
            files.add(_module_file(item))
        object.__setattr__(self, "model_definition", model_source)
        object.__setattr__(self, "loss_definition", loss_source)
        object.__setattr__(self, "implementation_hash", _files_hash(files))
        object.__setattr__(
            self,
            "batch_adapter",
            TensorBatchAdapter(
                example=self.example_batch,
                collate_fn=self.collate_fn or _collate_tensors,
            ),
        )
        if self.batch_size <= 0:
            raise TaskError("batch size must be positive")
        evidence = self.initialization_evidence
        if evidence is not None:
            factory = self.model_init

            # `wraps` lets the fingerprint, and a later `replace`, see `factory`.
            @functools.wraps(factory)
            def verified_factory() -> nn.Module:
                evidence.verify_source()
                model = factory()
                evidence.verify_model(model)
                return model

            object.__setattr__(self, "model_init", verified_factory)

    @property
    def optimizer_registration(self) -> OptimizerRegistration | None:
        """The custom optimizer registration, or None for a built-in optimizer."""
        optimizer = self.optimizer
        return optimizer if isinstance(optimizer, OptimizerRegistration) else None

    @property
    def initialization_mode(self) -> Initialization:
        if self.initialization_evidence is not None:
            return "accounted_private_pretrained"
        return self.initialization

    def check_initialization(
        self,
        initialization: str,
        provenance: AccountedInitializationProvenance | None,
    ) -> None:
        evidence = self.initialization_evidence
        if initialization == "accounted_private_pretrained":
            if (
                evidence is None
                or provenance is None
                or evidence.provenance != provenance
            ):
                raise TaskError(
                    "matching locally verified initialization evidence required"
                )
        elif evidence is not None or provenance is not None:
            raise TaskError("accounted initialization cannot be declared public")

    def check_definition(self, specification: TaskTrainingSpec) -> None:
        """Bind trusted stateless task callbacks to the group's declared semantics.

        Stateful task transforms need a separately versioned state contract.
        Hash agreement does not attest the behavior of arbitrary Python code.
        """
        self.check_initialization(
            specification.initialization, specification.initialization_provenance
        )
        expected = {
            "description": (
                _text_hash(self.description),
                specification.task_definition_hash,
            ),
            "code": (
                self.implementation_hash,
                specification.implementation_hash,
            ),
            "example batch structure": (
                self.batch_adapter.definition_hash,
                specification.batch_definition_hash,
            ),
            "per_example_loss": (
                _text_hash(self.loss_definition),
                specification.loss_definition_hash,
            ),
            "privacy unit": (self.privacy_unit, specification.record_unit),
        }
        for name, (actual, declared) in expected.items():
            if actual != declared:
                raise TaskError(f"task {name} differs from the shared draft")
