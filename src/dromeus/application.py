"""Turn a training task into a shared plan and a node's prepared training."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import yaml
from pydantic import ValidationError
from torch.utils.data import Dataset

from dromeus.errors import ConfigError, PlanError, PrivacyError, TaskError
from dromeus.manifests.canonical import (
    canonical_hash,
    parse_draft_yaml,
    validate_sealed_draft,
)
from dromeus.manifests.models import (
    ApplicationTaskContract,
    ArtifactCodec,
    ConsensusSketchConfig,
    DivergencePolicy,
    DraftRunSpec,
    EnvironmentFingerprint,
    NoLoCoConfig,
    PrivacyPolicy,
    TaskTrainingSpec,
    TensorSchema,
    TransportLimits,
)
from dromeus.membership.formation import FormationResult
from dromeus.runtime import (
    FailureConfig,
    MetricsService,
    TrainingConfig,
    build_algorithm,
)
from dromeus.training.privacy import ReservationStore
from dromeus.training.private_model import describe_private_model
from dromeus.training.private_trainer import PrivateTrainer
from dromeus.training.state import InitialCheckpoint
from dromeus.training.task import Optimizer, TrainingTask
from dromeus.training.trainer import PyTorchTrainer
from dromeus.training.versions import torch_release

DEFAULT_TRANSPORT = TransportLimits(
    max_payload_bytes=8 * 1024 * 1024,
    max_retries=3,
    retry_timeout_seconds=5.0,
    chunk_size_bytes=1024 * 1024,
    window_size=4,
)
_MIB = 1024 * 1024
# Slowest transfer rate the default lifetime allows for a whole artifact.
_MIN_TRANSFER_BYTES_PER_SECOND = 256 * 1024


def model_state_bytes(task: TrainingTask) -> int:
    """Bytes of the model's state: the size of an initial checkpoint's tensors."""
    model = task.model_init()
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def default_transport(model_bytes: int) -> TransportLimits:
    """Transport limits that fit a model whose state is `model_bytes`.

    The initial checkpoint is one artifact of the model's state; a round's update
    bundle carries two (outer gradient and slow weights). Small models keep the
    fixed defaults; larger ones get room for both, and a transfer lifetime that
    allows a slow link to finish one artifact.
    """
    artifact = model_bytes + _MIB  # tensors plus their safetensors header
    if 2 * artifact <= DEFAULT_TRANSPORT.max_payload_bytes:
        return DEFAULT_TRANSPORT
    return TransportLimits.model_validate(
        {
            **DEFAULT_TRANSPORT.model_dump(),
            "max_payload_bytes": 2 * artifact,
            # Single messages stay well under AXL's 16 MiB message limit.
            "max_message_payload_bytes": DEFAULT_TRANSPORT.max_payload_bytes,
            "max_artifact_bytes": artifact,
            "artifact_store_capacity_bytes": 2 * artifact,
            "transfer_lifetime_seconds": max(
                DEFAULT_TRANSPORT.transfer_lifetime_limit,
                artifact / _MIN_TRANSFER_BYTES_PER_SECOND,
            ),
        }
    )


def _check_transport_fits(transport: TransportLimits, model_bytes: int) -> None:
    if transport.artifact_size_limit < model_bytes:
        raise PlanError(
            f"transport artifact limit ({transport.artifact_size_limit} bytes) is "
            f"smaller than the model's state ({model_bytes} bytes); the initial "
            "checkpoint could not be sent. Leave transport unset to size it to "
            "the model"
        )
    if transport.max_update_bundle_bytes < 2 * model_bytes:
        raise PlanError(
            f"transport payload limit ({transport.max_update_bundle_bytes} bytes) is "
            f"smaller than a round's update ({2 * model_bytes} bytes). Leave "
            "transport unset to size it to the model"
        )


def definition_hash(definition: str) -> str:
    """Identify an application-supplied semantic definition."""
    return hashlib.sha256(definition.encode()).hexdigest()


def code_hash(*modules: ModuleType | Path) -> str:
    """Identify code by its source files, for example an optimizer registration's
    `implementation_hash`.

    Hashes the source files of the given modules (or paths) in order. Every node
    must install identical files. Agreement shows the files match; it does not
    verify what the code does.
    """
    if not modules:
        raise TaskError("code_hash needs at least one module or path")
    digest = hashlib.sha256()
    for module in modules:
        if isinstance(module, Path):
            path = module
        else:
            source = inspect.getsourcefile(module)
            if source is None:
                raise TaskError(f"module has no source file: {module.__name__}")
            path = Path(source)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


@dataclass(frozen=True)
class NoLoCo:
    """NoLoCo outer-step settings shared by the group.

    Updates are compressed by default: the outer gradient sends its largest
    `top_k_fraction` of entries as int8 (the rest carry over to later rounds as
    local error feedback) and slow weights are sent as int8, about a fifth of the
    exact size. Set `top_k_fraction=None` to send exact float32 values.
    """

    alpha: float = 0.5
    beta: float = 0.7
    gamma: float = 0.7
    # 0.45 kept accuracy within one point of exact updates in the M2 benchmarks;
    # 0.10 lost five points.
    top_k_fraction: float | None = 0.45

    def codecs(self) -> tuple[ArtifactCodec, ...]:
        if self.top_k_fraction is None:
            return (
                ArtifactCodec(artifact_name="outer_gradient", codec_id="identity"),
                ArtifactCodec(artifact_name="slow_weights", codec_id="identity"),
            )
        return (
            ArtifactCodec(
                artifact_name="outer_gradient",
                codec_id="topk-bitmap-int8",
                top_k_fraction=self.top_k_fraction,
                lossy_allowed=True,
            ),
            ArtifactCodec(
                artifact_name="slow_weights",
                codec_id="dense-int8",
                lossy_allowed=True,
            ),
        )


@dataclass(frozen=True)
class Privacy:
    """Record-level differential privacy for every node's local training.

    The privacy horizon is the run's total training steps (rounds x steps per round).
    Use `randomness="reproducible_public_benchmark"` only for seeded research
    runs on public data; real private runs use the default `"secure"`.
    """

    max_grad_norm: float
    noise_multiplier: float
    delta: float
    epsilon_limit: float | None = None
    randomness: Literal["secure", "reproducible_public_benchmark"] = "secure"

    def policy(self, max_logical_steps: int) -> PrivacyPolicy:
        try:
            return PrivacyPolicy(
                max_grad_norm=self.max_grad_norm,
                noise_multiplier=self.noise_multiplier,
                delta=self.delta,
                max_logical_steps=max_logical_steps,
                epsilon_limit=self.epsilon_limit,
                randomness_profile=self.randomness,
            )
        except ValidationError as error:
            raise PrivacyError(f"invalid privacy settings: {error}") from error


@dataclass(frozen=True)
class LocalData:
    """This node's own records and limits; never sent to peers.

    `dataset_id` names this exact copy of the data (for example a file hash);
    checkpoints and privacy spending are bound to it. A private run needs
    `privacy_ledger`, the node's durable privacy-spending record.
    `micro_batch_size` caps how many examples are processed at once; it never
    changes the training batch. `seed` makes ordinary or public-benchmark runs
    reproducible; secure private runs refuse it.
    """

    dataset: Dataset[Any]
    dataset_id: str
    privacy_ledger: ReservationStore | None = None
    micro_batch_size: int = 1
    seed: int | None = None


def installed_versions() -> tuple[str, str]:
    """Dromeus and PyTorch versions installed on this machine."""
    return importlib.metadata.version("dromeus"), torch_release()


def bundled_axl_version() -> str | None:
    """Commit of the AXL build installed with Dromeus (`dromeus-axl`).

    None on platforms that have no bundled build; nodes there run their own AXL.
    """
    try:
        import dromeus_axl
    except ImportError:
        return None
    return dromeus_axl.AXL_COMMIT


def _axl_version(requested: str | None) -> str:
    version = requested or bundled_axl_version()
    if version is None:
        raise PlanError(
            "no AXL is bundled for this platform; pass axl_version naming the AXL "
            "build every node runs"
        )
    return version


def describe_task(
    task: TrainingTask, *, sampling: Literal["poisson", "shuffle"]
) -> TaskTrainingSpec:
    """The shared training specification for a task, without opening records."""
    evidence = task.initialization_evidence
    provenance = evidence.provenance if evidence is not None else None
    task.check_initialization(task.initialization_mode, provenance)
    model = task.model_init()
    report = describe_private_model(model, gradient_backend=task.gradient_backend)
    optimizer = task.optimizer
    if isinstance(optimizer, Optimizer):
        selected = optimizer.specification(report.trainable_parameter_names)
    else:
        selected = optimizer.describe(model)
    try:
        return TaskTrainingSpec(
            optimizer=selected,
            batch_size=task.batch_size,
            sampling=sampling,
            schedule=task.lr_schedule,
            initialization=task.initialization_mode,
            initialization_provenance=provenance,
            evaluation_provenance="public_fixed_holdout"
            if task.compute_metrics
            else "disabled",
            task_definition_hash=definition_hash(task.description),
            implementation_hash=task.implementation_hash,
            batch_definition_hash=task.batch_adapter.definition_hash,
            loss_definition_hash=definition_hash(task.loss_definition),
            record_unit=task.privacy_unit,
            gradient_backend=report.gradient_backend,
            trainable_parameter_names=report.trainable_parameter_names,
            parameter_aliases=report.parameter_aliases,
            public_buffer_hashes=dict(report.public_buffer_hashes),
            frozen_parameter_hashes=dict(report.frozen_parameter_hashes),
        )
    except ValidationError as error:
        raise TaskError(f"task cannot be described: {error}") from error


def draft_for_task(
    task: TrainingTask,
    *,
    run_id: str,
    num_nodes: int,
    num_rounds: int,
    steps_per_round: int,
    axl_version: str | None = None,
    noloco: NoLoCo | None = None,
    privacy: Privacy | None = None,
    transport: TransportLimits | None = None,
    divergence: DivergencePolicy | None = None,
    seed: int = 0,
) -> DraftRunSpec:
    """Build the shared plan for a task; every hash is computed here."""
    noloco = noloco or NoLoCo()
    dromeus_version, pytorch_version = installed_versions()
    model_hash = definition_hash(task.model_definition)
    training = describe_task(task, sampling="poisson" if privacy else "shuffle")
    model_bytes = model_state_bytes(task)
    if transport is None:
        transport = default_transport(model_bytes)
    else:
        _check_transport_fits(transport, model_bytes)
    try:
        return DraftRunSpec(
            run_id=run_id,
            model_id="application",
            model_definition_hash=model_hash,
            dataset=ApplicationTaskContract(
                task_id="application",
                definition_hash=training.task_definition_hash,
            ),
            expected_participant_count=num_nodes,
            environment=EnvironmentFingerprint(
                dromeus_version=dromeus_version,
                pytorch_version=pytorch_version,
                axl_version=_axl_version(axl_version),
                model_definition_hash=model_hash,
            ),
            local_steps=steps_per_round,
            round_count=num_rounds,
            peer_scheduler_seed=seed,
            codec_id="safetensors",
            transport=transport,
            consensus_sketch=ConsensusSketchConfig(seed=seed),
            training=training,
            algorithm_config=NoLoCoConfig(
                alpha=noloco.alpha,
                beta=noloco.beta,
                gamma=noloco.gamma,
                inner_steps=steps_per_round,
            ),
            artifact_codecs=noloco.codecs(),
            privacy=privacy.policy(steps_per_round * num_rounds) if privacy else None,
            divergence_detection=divergence,
        )
    except ValidationError as error:
        raise PlanError(f"invalid plan settings: {error}") from error


def make_plan(
    task: TrainingTask,
    path: Path | str,
    *,
    run_id: str,
    num_nodes: int,
    num_rounds: int,
    steps_per_round: int,
    axl_version: str | None = None,
    noloco: NoLoCo | None = None,
    privacy: Privacy | None = None,
    transport: TransportLimits | None = None,
    divergence: DivergencePolicy | None = None,
    seed: int = 0,
) -> str:
    """Write the group's shared plan for `task` to `path`; return its hash.

    Run once, by one person, then give the file to every node. Every hash and
    the Dromeus and PyTorch versions are filled in from this machine, and the
    AXL version from the bundled AXL unless `axl_version` names another build.
    """
    draft = draft_for_task(
        task,
        run_id=run_id,
        num_nodes=num_nodes,
        num_rounds=num_rounds,
        steps_per_round=steps_per_round,
        axl_version=axl_version,
        noloco=noloco,
        privacy=privacy,
        transport=transport,
        divergence=divergence,
        seed=seed,
    )
    text = yaml.safe_dump(
        draft.model_dump(mode="json", exclude_none=True), sort_keys=False
    )
    Path(path).write_text(text, encoding="utf-8")
    return canonical_hash(draft)


def load_draft(path: Path | str) -> DraftRunSpec:
    """Read and validate a plan file."""
    try:
        return parse_draft_yaml(Path(path))
    except OSError as error:
        raise ConfigError(f"cannot read plan {path}: {error}") from error


def check_environment(draft: DraftRunSpec) -> None:
    """Refuse a plan made for a different Dromeus or PyTorch version."""
    dromeus_version, pytorch_version = installed_versions()
    for name, declared, installed in (
        ("Dromeus", draft.environment.dromeus_version, dromeus_version),
        ("PyTorch", draft.environment.pytorch_version, pytorch_version),
    ):
        if declared != installed:
            raise PlanError(
                f"plan requires {name} {declared}; this machine has {installed}"
            )


def require_task_matches(draft: DraftRunSpec, task: TrainingTask) -> None:
    """Refuse a plan that was not made from this task."""
    if definition_hash(task.model_definition) != draft.model_definition_hash:
        raise PlanError("plan model definition differs from this task")
    local = describe_task(task, sampling=draft.training.sampling)
    if local != draft.training:
        shared = draft.training.model_dump()
        differing = sorted(
            name for name, value in local.model_dump().items() if shared[name] != value
        )
        raise PlanError("plan training differs from this task: " + ", ".join(differing))


def check_plan(path: Path | str, task: TrainingTask) -> None:
    """Check a plan file against this task and this machine before running.

    Raises `PlanError` naming what differs. Every node should run this check;
    `Node.run` performs it too.
    """
    draft = load_draft(path)
    check_environment(draft)
    require_task_matches(draft, task)


def prepare_task(
    *,
    draft: DraftRunSpec,
    task: TrainingTask,
    data: LocalData,
    evaluation_interval: int = 1,
) -> PreparedApplication:
    """Prepare this node's training for the group's draft."""
    require_task_matches(draft, task)
    specification = draft.training
    trainer: PyTorchTrainer
    if draft.privacy is not None:
        if data.privacy_ledger is None:
            raise PrivacyError("private task requires a persistent privacy ledger")
        trainer = PrivateTrainer(
            task=task,
            dataset=data.dataset,
            policy=draft.privacy,
            specification=specification,
            run_id=draft.run_id,
            local_data_identity=data.dataset_id,
            reservation_store=data.privacy_ledger,
            max_physical_batch_size=data.micro_batch_size,
            research_seed=data.seed,
        )
    else:
        from dromeus.training.ordinary_task import OrdinaryTaskTrainer

        trainer = OrdinaryTaskTrainer(
            task=task,
            dataset=data.dataset,
            specification=specification,
            local_data_identity=data.dataset_id,
            max_logical_steps=draft.local_steps * draft.round_count,
            research_seed=data.seed if data.seed is not None else 0,
            max_physical_batch_size=data.micro_batch_size,
        )
    return prepare_trainer(
        draft=draft,
        trainer=trainer,
        model_definition=task.model_definition,
        evaluation_interval=evaluation_interval,
    )


@dataclass(frozen=True, slots=True)
class PreparedApplication:
    """A validated application workload ready for fixed-group formation."""

    _draft_hash: str
    _trainer: PyTorchTrainer
    _model_definition: str
    _evaluation_interval: int

    @property
    def tensor_schema(self) -> TensorSchema:
        return self._trainer.tensor_schema

    def validate_draft(self, draft: DraftRunSpec) -> None:
        if draft.privacy is not None:
            if (
                not isinstance(self._trainer, PrivateTrainer)
                or self._trainer.policy != draft.privacy
                or self._trainer.specification != draft.training
            ):
                raise PrivacyError("private preparation does not match plan")
            self._trainer.weights()
        if canonical_hash(draft) != self._draft_hash:
            raise PlanError("prepared application plan does not match")

    def create_initial_checkpoint(self, path: Path) -> InitialCheckpoint:
        return self._trainer.create_initial_checkpoint(
            path, model_definition=self._model_definition
        )

    @property
    def private_trainer(self) -> PrivateTrainer | None:
        return self._trainer if isinstance(self._trainer, PrivateTrainer) else None

    def export_model(self, path: Path) -> None:
        """Explicit model-only private export; training archives remain local."""
        if not isinstance(self._trainer, PrivateTrainer):
            raise PrivacyError("model-only private export requires a private adapter")
        self._trainer.export_model(path)

    def build_config(
        self,
        *,
        result: FormationResult,
        local_public_key: str,
        output_dir: Path,
        metrics_publisher: MetricsService | None = None,
    ) -> TrainingConfig:
        validate_sealed_draft(result.manifest, expected_draft_hash=self._draft_hash)
        if canonical_hash(result.manifest) != result.manifest_hash:
            raise PlanError("formed manifest hash does not match its contents")
        if result.manifest.tensor_schema != self.tensor_schema:
            raise PlanError("formed tensor schema does not match application")
        if local_public_key not in {
            member.public_key for member in result.manifest.participants
        }:
            raise PlanError("local key is not a formed participant")
        durable = FailureConfig.for_output_dir(output_dir)
        return TrainingConfig(
            algorithm=build_algorithm(manifest=result.manifest, trainer=self._trainer),
            load_checkpoint=self._trainer.load_checkpoint,
            run_store=durable.run_store,
            artifact_root=durable.artifact_root,
            metrics_publisher=metrics_publisher,
            evaluation_interval=self._evaluation_interval,
        )


def prepare_trainer(
    *,
    draft: DraftRunSpec,
    trainer: PyTorchTrainer,
    model_definition: str,
    evaluation_interval: int = 1,
) -> PreparedApplication:
    """Bind a fresh trainer to the draft, before any AXL or formation work."""
    if draft.privacy is not None:
        if not isinstance(trainer, PrivateTrainer):
            raise PrivacyError("private policy requires the owned private adapter")
        if draft.privacy != trainer.policy or draft.training != trainer.specification:
            raise PrivacyError("private trainer policy or specification mismatch")
    elif isinstance(trainer, PrivateTrainer):
        raise PrivacyError("private adapter requires a private manifest")
    if definition_hash(model_definition) != draft.model_definition_hash:
        raise PlanError("model definition does not match shared plan")
    if evaluation_interval <= 0:
        raise ConfigError("evaluation interval must be positive")
    if trainer.completed_steps:
        raise TaskError("prepare a fresh trainer before formation")
    trainer.weights()
    outer_policy = draft.model_dump(
        mode="json",
        include={
            "algorithm_id",
            "algorithm_config",
            "artifact_codecs",
            "codec_id",
            "local_steps",
            "round_count",
            "privacy",
            "training",
        },
    )
    outer_identity = definition_hash(
        json.dumps(outer_policy, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
    trainer.bind_contract(
        ":".join(
            (
                "application-restore",
                draft.model_definition_hash,
                canonical_hash(draft.dataset),
                canonical_hash(draft.training),
                outer_identity,
            )
        )
    )
    return PreparedApplication(
        canonical_hash(draft), trainer, model_definition, evaluation_interval
    )
