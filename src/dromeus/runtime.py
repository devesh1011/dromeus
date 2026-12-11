"""Node runtime lifecycle."""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol, TypeAlias

import numpy as np

from dromeus.algorithms.codec import (
    BitmapTopKInt8Codec,
    DenseInt8Codec,
    IdentityCodec,
)
from dromeus.algorithms.noloco import NoLoCoAlgorithm
from dromeus.errors import ConfigError, RunError
from dromeus.gossip.axl import (
    AXLFailureBroadcaster,
    AXLPairTransport,
    decode_run_failure,
)
from dromeus.gossip.engine import GossipEngine
from dromeus.gossip.interfaces import (
    GossipAlgorithm,
    RoundCommit,
    RunFailure,
)
from dromeus.gossip.peer_scheduler import PeerScheduler
from dromeus.manifests.canonical import canonical_hash, validate_sealed_expectation
from dromeus.manifests.models import (
    NOLOCO_ALGORITHM_ID,
    ApplicationTaskContract,
    ConsensusSketchMessage,
    DraftRunSpec,
    EnvironmentFingerprint,
    Invitation,
    SealedManifest,
    SealedManifestExpectation,
    TensorSchema,
)
from dromeus.membership.formation import FormationProtocol, FormationResult
from dromeus.persistence.archive import ArchiveState
from dromeus.persistence.run_store import RunStore
from dromeus.protocol.models import MessageType, ResumeMessage
from dromeus.telemetry.consensus import (
    ConsensusObservation,
    LiveConsensusTelemetry,
)
from dromeus.telemetry.divergence import DetectorSnapshot
from dromeus.telemetry.divergence_monitor import DivergenceMonitor
from dromeus.telemetry.events import (
    BoundedEventSink,
    EventSink,
    append_record,
    emit_event,
)
from dromeus.telemetry.evidence import (
    ConsensusObservationEvidence,
    ConsensusSketchSentEvidence,
    NodeConsensusDistanceEvidence,
    RunFailedEvidence,
)
from dromeus.telemetry.lifecycle import RunResumedRecord
from dromeus.telemetry.metrics import MetricsPublisher
from dromeus.training.base import WeightTrainer
from dromeus.training.private_trainer import PrivateTrainer
from dromeus.training.state import InitialCheckpoint
from dromeus.transport.interface import AsyncTransport
from dromeus.transport.receiver import MessageChannel


class NodeRuntimeError(RunError):
    """The node runtime lifecycle was used out of order."""


# Why a run ended when this node was stopped (Ctrl-C, SIGTERM or `stop()`).
NODE_STOPPED = "node stopped before the run completed"


class PeerRunFailureError(RunError):
    """A sealed peer announced terminal run failure."""


class NodeState(StrEnum):
    CREATED = "created"
    FORMING = "forming"
    READY = "ready"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    STOPPED = "stopped"


class MetricsService(MetricsPublisher, Protocol):
    """Metrics publisher with an optional runtime-owned task lifecycle."""

    async def start(self) -> None: ...

    async def stop(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ConsensusCompletionReceipt:
    """Local observation bound to one sealed run; not a collective receipt."""

    version: int
    run_id: str
    manifest_hash: str
    node_public_key: str
    final_round: int
    participant_keys: tuple[str, ...]
    received_member_keys: tuple[str, ...]
    report_completed: bool
    dropped: int


@dataclass(frozen=True, slots=True)
class ConsensusCompletionPolicy:
    """Optional application coordination with one bounded completion deadline.

    The barrier must validate all expected participants' bound local-completion
    receipts before returning. The library does not provide a storage service or
    treat bridge send completion as peer acknowledgement.
    """

    timeout_seconds: float
    barrier: Callable[[ConsensusCompletionReceipt, float], Awaitable[None]]

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("positive finite consensus completion timeout required")
        if not callable(self.barrier):
            raise ValueError("consensus completion barrier required")


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """Dependencies needed to run the formed node's local training."""

    algorithm: GossipAlgorithm
    load_checkpoint: Callable[[Path], None]
    run_store: RunStore
    artifact_root: Path
    metrics_publisher: MetricsService | None = None
    evaluation_interval: int = 5
    consensus_completion: ConsensusCompletionPolicy | None = None

    def __post_init__(self) -> None:
        if self.evaluation_interval <= 0:
            raise ValueError("evaluation interval must be positive")


@dataclass(frozen=True, slots=True)
class FailureConfig:
    """Durable dependencies available immediately after formation."""

    run_store: RunStore
    artifact_root: Path

    @classmethod
    def for_output_dir(cls, output_dir: Path) -> FailureConfig:
        return cls(
            run_store=RunStore(output_dir / "run-store"),
            artifact_root=output_dir / "rounds",
        )


@dataclass(frozen=True, slots=True)
class InitiatorFormation:
    """Immutable inputs for initiator formation."""

    checkpoint_path: Path
    tensor_schema: TensorSchema
    enrollment_expires_at: datetime | None = None
    join_timeout_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ParticipantFormation:
    """Immutable inputs for participant formation."""

    invitation: Invitation
    join_timeout_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class ResumeFormation:
    """Resume the unfinished run in the node's run store after a restart.

    ``timeout_seconds`` bounds the wait for every other member to restart.
    """

    timeout_seconds: float

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


FormationRequest: TypeAlias = (
    InitiatorFormation | ParticipantFormation | ResumeFormation
)


@dataclass(frozen=True, slots=True)
class NodeRunResult:
    """Immutable terminal result from one complete node lifecycle."""

    formation: FormationResult
    commits: tuple[RoundCommit, ...]
    # Event log records lost because the log could not keep up or did not
    # drain at shutdown; `dromeus watch` and `on_progress` never saw them.
    events_dropped: int = 0


TrainingFactory: TypeAlias = Callable[[FormationResult], TrainingConfig]
ReadyHook: TypeAlias = Callable[[FormationResult], None | Awaitable[None]]
# How long shutdown waits for queued event records to reach the log. A healthy
# disk drains in milliseconds; a stuck one delays shutdown by at most this.
_EVENT_DRAIN_SECONDS = 2.0
CompletionHook: TypeAlias = Callable[[NodeRunResult], None | Awaitable[None]]


class PreparedTraining(Protocol):
    """Application-owned workload, validated before network startup."""

    @property
    def tensor_schema(self) -> TensorSchema | None: ...

    def validate_draft(self, draft: DraftRunSpec) -> None: ...

    def create_initial_checkpoint(self, path: Path) -> InitialCheckpoint: ...

    def build_config(
        self,
        *,
        result: FormationResult,
        local_public_key: str,
        output_dir: Path,
        metrics_publisher: MetricsService | None = None,
    ) -> TrainingConfig: ...


WorkloadFactory: TypeAlias = Callable[[DraftRunSpec], PreparedTraining]


def private_preparation_for_node(
    draft: DraftRunSpec,
    prepared: PreparedTraining,
) -> PrivateTrainer | None:
    """Check the optional owned private preflight before a node opens AXL."""
    trainer = getattr(prepared, "private_trainer", None)
    if draft.privacy is None:
        return None
    if (
        not isinstance(trainer, PrivateTrainer)
        or trainer.policy != draft.privacy
        or trainer.specification != draft.training
    ):
        raise ValueError("private node requires owned preparation before AXL startup")
    trainer.weights()
    return trainer


def build_algorithm(
    *, manifest: SealedManifest, trainer: WeightTrainer
) -> GossipAlgorithm:
    """Construct the manifest-selected algorithm behind one runtime seam."""
    if manifest.privacy is not None:
        if (
            not isinstance(trainer, PrivateTrainer)
            or trainer.policy != manifest.privacy
            or trainer.specification != manifest.training
        ):
            raise ValueError(
                "private manifest requires matching prepared private trainer"
            )
        trainer.weights()
    if manifest.algorithm_id != NOLOCO_ALGORITHM_ID:
        raise ValueError("unsupported runtime algorithm")
    settings = {setting.artifact_name: setting for setting in manifest.artifact_codecs}
    codec_ids = {name: setting.codec_id for name, setting in settings.items()}
    outer_setting = settings["outer_gradient"]
    if outer_setting.codec_id == "identity":
        artifact_codecs = {
            "outer_gradient": IdentityCodec("identity"),
            "slow_weights": IdentityCodec("identity"),
        }
    else:
        if outer_setting.top_k_fraction is None:
            raise ValueError("compressed outer gradient requires top-k fraction")
        artifact_codecs = {
            "outer_gradient": BitmapTopKInt8Codec(
                manifest.tensor_schema,
                top_k_fraction=outer_setting.top_k_fraction,
            ),
            "slow_weights": DenseInt8Codec(manifest.tensor_schema),
        }
    return NoLoCoAlgorithm(
        trainer=trainer,
        tensor_schema=manifest.tensor_schema,
        config=manifest.algorithm_config,
        artifact_codecs=artifact_codecs,
        manifest_codec_ids=codec_ids,
    )


async def _cancel_and_wait(task: asyncio.Task[object]) -> None:
    """Cancel `task` and wait for it to end.

    The task's own outcome belongs to whoever awaits it, so it is not raised
    here; a cancellation of the caller still propagates.
    """
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _keeps_prepared_round(
    manifest: SealedManifest,
    local_key: str,
    round_id: int,
    reports: dict[str, ResumeMessage],
) -> bool:
    """Whether a prepared round stays: solo, or its peer prepared or confirmed it.

    A peer confirms round r only after this node's prepare for r was durable,
    so a peer that has neither cannot have moved past r and will redo it.
    """
    pairing = PeerScheduler(
        manifest.participants, seed=manifest.peer_scheduler_seed
    ).schedule(round_id)
    peer = pairing.peer_for(local_key)
    if peer is None:
        return True
    report = reports[peer]
    return report.confirmed_round >= round_id or report.prepared_round == round_id


def stored_run_to_resume(
    run_store: RunStore, draft: DraftRunSpec
) -> SealedManifest | None:
    """Return the unfinished run of this plan in ``run_store``, or None if empty.

    Raises ``ConfigError`` when the store holds a run that cannot be resumed:
    another plan's run, a completed run, or a private run.
    """
    if not run_store.exists():
        return None
    manifest = run_store.load_manifest()
    holds = f"{run_store.root} holds run {manifest.run_id}"
    if manifest.draft_hash != canonical_hash(draft):
        raise ConfigError(
            f"{holds} of a different plan; use a new output_dir or run_id"
        )
    terminal = run_store.load_state().terminal
    if terminal is not None and terminal.result == "complete":
        raise ConfigError(
            f"{holds}, which is already complete; use a new output_dir to train again"
        )
    if manifest.privacy is not None:
        raise ConfigError(
            f"{holds}, a private run, which cannot be resumed; "
            "start a new run with a new run_id and output_dir"
        )
    return manifest


class NodeRuntime:
    """Own formation and post-formation training lifecycle."""

    def __init__(
        self,
        *,
        transport: AsyncTransport,
        draft: DraftRunSpec,
        environment: EnvironmentFingerprint,
        dataset: ApplicationTaskContract,
        artifact_root: Path,
        event_sink: EventSink | None = None,
        failure: FailureConfig | None = None,
        local_tensor_schema: TensorSchema | None = None,
        private_trainer: PrivateTrainer | None = None,
    ) -> None:
        if draft.privacy is not None:
            if (
                private_trainer is None
                or private_trainer.policy != draft.privacy
                or private_trainer.specification != draft.training
            ):
                raise ValueError(
                    "private runtime requires owned preflight before formation"
                )
            private_trainer.weights()
        self._private_trainer = private_trainer
        self._draft = draft
        self._transport = transport
        self._event_delivery = (
            BoundedEventSink(event_sink, capacity=256)
            if event_sink is not None
            else None
        )
        self._event_sink = (
            self._event_delivery if self._event_delivery is not None else event_sink
        )
        if self._event_delivery is not None:
            self._event_delivery.start()
        self._formation = FormationProtocol(
            transport=transport,
            draft=draft,
            environment=environment,
            dataset=dataset,
            transport_limits=draft.transport,
            artifact_root=artifact_root,
            event_sink=self._event_sink,
            local_tensor_schema=local_tensor_schema,
        )
        self._state = NodeState.CREATED
        self._result: FormationResult | None = None
        self._training: TrainingConfig | None = None
        self._failure = failure
        self._engine: GossipEngine | None = None
        self._consensus_telemetry: LiveConsensusTelemetry | None = None
        self._heartbeats: asyncio.Task[None] | None = None
        self._consensus_completion_tasks: set[asyncio.Task[None]] = set()
        self._divergence_monitor: DivergenceMonitor | None = None
        self._local_public_key: str | None = None
        self._run_task: asyncio.Task[tuple[RoundCommit, ...]] | None = None
        self._control_task: asyncio.Task[None] | None = None
        self._remote_failure: PeerRunFailureError | None = None
        self._terminal_lock = asyncio.Lock()
        # Run-store state a resume continues from, after the in-doubt round.
        self._resumed: ArchiveState | None = None

    @property
    def event_sink(self) -> EventSink | None:
        """Runtime event facade shared by node metrics and warning producers."""
        return self._event_sink

    @property
    def divergence_status(self) -> DetectorSnapshot | None:
        """Latest local detector state, independent of warning delivery."""
        return self._divergence_monitor.snapshot if self._divergence_monitor else None

    @property
    def telemetry_delivery_dropped(self) -> int:
        """Dropped/failed event deliveries, including runs without a detector."""
        return self._event_delivery.dropped if self._event_delivery else 0

    def _failure_message(self, error: BaseException) -> str:
        return (
            "private run failed"
            if self._draft.privacy is not None
            else str(error)[:1024]
        )

    @property
    def state(self) -> NodeState:
        return self._state

    def configure_training(self, training: TrainingConfig) -> None:
        """Attach the local trainer once fixed membership has formed."""
        if self._state is not NodeState.READY:
            raise NodeRuntimeError(f"cannot configure training from {self._state}")
        if self._training is not None:
            raise NodeRuntimeError("training is already configured")
        if self._draft.privacy is not None:
            if (
                getattr(training.algorithm, "trainer", None)
                is not self._private_trainer
            ):
                raise ValueError("private runtime configuration changed its trainer")
            assert self._private_trainer is not None
            self._private_trainer.weights()
        self._training = training

    async def run_to_completion(
        self,
        *,
        formation: FormationRequest,
        training_factory: TrainingFactory,
        manifest_expectation: SealedManifestExpectation | None = None,
        ready_hook: ReadyHook | None = None,
        completion_hook: CompletionHook | None = None,
    ) -> NodeRunResult:
        """Own formation, validation, training, hooks, and cleanup ordering."""
        if self._failure is None:
            raise NodeRuntimeError(
                "run-to-completion requires pre-run failure persistence"
            )
        try:
            if isinstance(formation, InitiatorFormation):
                result = await self.initiate(
                    checkpoint_path=formation.checkpoint_path,
                    tensor_schema=formation.tensor_schema,
                    enrollment_expires_at=formation.enrollment_expires_at,
                    join_timeout_seconds=formation.join_timeout_seconds,
                )
            elif isinstance(formation, ResumeFormation):
                result = await self.resume(timeout_seconds=formation.timeout_seconds)
            else:
                result = await self.join(
                    invitation=formation.invitation,
                    join_timeout_seconds=formation.join_timeout_seconds,
                )

            try:
                if manifest_expectation is not None:
                    validate_sealed_expectation(manifest_expectation, result.manifest)
                training = await asyncio.to_thread(training_factory, result)
                self.configure_training(training)
                if ready_hook is not None:
                    hook_result = ready_hook(result)
                    if inspect.isawaitable(hook_result):
                        await hook_result
            except BaseException as error:
                await self.fail_before_run(error)
                raise

            commits = await self.run()
            terminal = NodeRunResult(formation=result, commits=commits)
            if completion_hook is not None:
                hook_result = completion_hook(terminal)
                if inspect.isawaitable(hook_result):
                    await hook_result
        finally:
            await self.stop()
        # Counted after stop, which drains the records the hooks just wrote.
        return replace(terminal, events_dropped=self.telemetry_delivery_dropped)

    async def fail_before_run(self, error: BaseException) -> None:
        """Persist and announce a formed node failure before training starts."""
        assert self._result is not None
        run_store, _ = self._failure_dependencies()
        reason = self._failure_message(error) or "node failed before training"
        persistence_error: Exception | None = None
        try:
            async with self._terminal_lock:
                if self._state is not NodeState.READY:
                    raise NodeRuntimeError(
                        f"cannot fail node before run from {self._state}"
                    )
                self._state = NodeState.FAILED
                try:
                    await asyncio.to_thread(self._initialize_run_store, run_store)
                    await asyncio.to_thread(
                        run_store.record_terminal,
                        "failed",
                        {"error_type": type(error).__name__, "error": reason},
                    )
                except Exception as failure:
                    persistence_error = failure
            try:
                local_key = await self._transport.local_public_key()
                self._local_public_key = local_key
                failure_broadcaster = self._create_failure_broadcaster()
                await failure_broadcaster.broadcast_run_failed(
                    RunFailure(
                        round_id=0,
                        error_type=type(error).__name__,
                        reason=reason,
                    )
                )
            except Exception:
                pass
            try:
                if self._local_public_key is not None:
                    await asyncio.to_thread(
                        append_record,
                        self._event_sink,
                        RunFailedEvidence(
                            run_id=self._result.manifest.run_id,
                            manifest_hash=self._result.manifest_hash,
                            node_id=self._local_public_key,
                            message_id="run-failed-0",
                            round_id=0,
                            error_type=type(error).__name__,
                            error=reason,
                        ),
                    )
            except Exception:
                pass
        finally:
            await self._cleanup()
        if persistence_error is not None:
            raise persistence_error

    async def initiate(
        self,
        *,
        checkpoint_path: Path,
        tensor_schema: TensorSchema,
        enrollment_expires_at: datetime | None = None,
        join_timeout_seconds: float | None = None,
    ) -> FormationResult:
        """Form as initiator using a checkpoint prepared by the local trainer."""
        await self._start_formation()
        try:
            result = await self._formation.initiate(
                checkpoint_path=checkpoint_path,
                tensor_schema=tensor_schema,
                enrollment_expires_at=enrollment_expires_at,
                join_timeout_seconds=join_timeout_seconds,
            )
        except BaseException:
            await self._fail()
            raise
        return self._ready(result)

    async def join(
        self, *, invitation: Invitation, join_timeout_seconds: float | None = None
    ) -> FormationResult:
        await self._start_formation()
        try:
            result = await self._formation.join(
                invitation=invitation, join_timeout_seconds=join_timeout_seconds
            )
        except BaseException:
            await self._fail()
            raise
        return self._ready(result)

    async def resume(self, *, timeout_seconds: float) -> FormationResult:
        """Rejoin the stored run's group and settle its in-doubt round.

        Every member must restart. A round this node prepared but did not
        confirm is kept when its peer confirmed or prepared it too, and redone
        otherwise; the peer of a kept round cannot be redoing it.
        """
        run_store, _ = self._failure_dependencies()
        manifest = await asyncio.to_thread(stored_run_to_resume, run_store, self._draft)
        if manifest is None:
            raise NodeRuntimeError(f"{run_store.root} holds no run to resume")
        checkpoint_path = await asyncio.to_thread(
            run_store.initial_checkpoint, manifest.initial_checkpoint_hash
        )
        state = await asyncio.to_thread(run_store.reopen)
        prepared = state.prepared_commit
        report = ResumeMessage(
            confirmed_round=state.committed_round,
            prepared_round=None if prepared is None else prepared.round_id,
        )
        await self._start_formation()
        try:
            result, reports = await self._formation.resume(
                manifest=manifest,
                checkpoint_path=checkpoint_path,
                incarnation=state.incarnation,
                report=report,
                timeout_seconds=timeout_seconds,
            )
            local_key = await self._transport.local_public_key()
            keep = prepared is not None and _keeps_prepared_round(
                manifest, local_key, prepared.round_id, reports
            )
            settled = await asyncio.to_thread(run_store.settle_prepared, keep=keep)
        except BaseException:
            await self._fail()
            raise
        self._resumed = settled
        append_record(
            self._event_sink,
            RunResumedRecord(
                run_id=manifest.run_id,
                manifest_hash=result.manifest_hash,
                node_id=local_key,
                incarnation=settled.incarnation,
                round_id=settled.committed_round + 1,
                prepared_round=report.prepared_round,
                prepared_kept=keep,
            ),
        )
        return self._ready(result)

    async def run(self) -> tuple[RoundCommit, ...]:
        """Load formed checkpoint, run gossip rounds, and persist terminal state."""
        async with self._terminal_lock:
            if self._state is not NodeState.READY:
                raise NodeRuntimeError(f"cannot run node from {self._state}")
            if self._training is None:
                raise NodeRuntimeError("training is not configured")
            assert self._result is not None
            self._state = NodeState.RUNNING
        run_task = asyncio.current_task()
        assert run_task is not None
        self._run_task = run_task
        initialized = False
        resumed = self._resumed
        start_round = 0 if resumed is None else resumed.committed_round + 1
        try:
            if resumed is not None and (
                self._failure is None
                or self._training.run_store.root.resolve()
                != self._failure.run_store.root.resolve()
            ):
                raise NodeRuntimeError("training must use the run store being resumed")
            await asyncio.to_thread(
                self._initialize_run_store, self._training.run_store
            )
            initialized = True
            await asyncio.to_thread(
                self._training.load_checkpoint, self._result.checkpoint_path
            )
            if resumed is not None:
                committed = await asyncio.to_thread(
                    self._training.run_store.load_committed_tensors
                )
                if committed is not None:
                    await asyncio.to_thread(
                        self._training.algorithm.load_checkpoint_tensors, committed
                    )
            local_key = await self._transport.local_public_key()
            self._local_public_key = local_key
            self._training.algorithm.configure_bundle_codec(
                artifact_root=self._training.artifact_root / "bundles",
                run_id=self._result.manifest.run_id,
                manifest_hash=self._result.manifest_hash,
                sender_public_key=local_key,
                algorithm_id=self._result.manifest.algorithm_id,
            )
            participants = frozenset(
                participant.public_key
                for participant in self._result.manifest.participants
            )
            services = self._formation.services
            pair_transport = await self._create_pair_transport(
                metadata_root=self._training.artifact_root / "bundle-metadata",
            )
            # Peers waiting on this node keep waiting while these arrive.
            self._heartbeats = asyncio.create_task(
                pair_transport.send_heartbeats(), name="dromeus-heartbeats"
            )
            formed_result = self._result
            assert formed_result is not None
            if resumed is not None:
                # Release messages held for the round this node resumes at.
                services.receiver.set_current_round(start_round)
                await services.receiver.advance_round(start_round)

            async def receive_consensus_sketch(
                timeout_seconds: float,
            ) -> ConsensusSketchMessage:
                envelope = await services.receiver.receive(
                    MessageChannel.TELEMETRY,
                    timeout_seconds=timeout_seconds,
                )
                if (
                    envelope.message_type is not MessageType.CONSENSUS_SKETCH
                    or envelope.round_id is None
                ):
                    raise ValueError("received invalid consensus sketch envelope")
                return ConsensusSketchMessage(
                    sender_public_key=envelope.sender_public_key,
                    round_id=envelope.round_id,
                    payload=envelope.payload,
                )

            async def publish_consensus_sketch(
                round_id: int, sketch: np.ndarray
            ) -> None:
                broadcast = await pair_transport.broadcast_consensus_sketch(
                    round_id=round_id,
                    sketch=sketch,
                )
                append_record(
                    self._event_sink,
                    ConsensusSketchSentEvidence(
                        run_id=formed_result.manifest.run_id,
                        manifest_hash=formed_result.manifest_hash,
                        node_id=local_key,
                        message_id=(
                            f"consensus-sketch-metric-{local_key[:8]}-{round_id}"
                        ),
                        round_id=round_id,
                        payload_bytes=broadcast.payload_bytes,
                        recipient_count=broadcast.recipient_count,
                        successful_recipient_count=(
                            broadcast.successful_recipient_count
                        ),
                        retry_count=broadcast.retry_count,
                    ),
                )

            detector_policy = self._result.manifest.divergence_detection
            if detector_policy is not None:
                self._divergence_monitor = DivergenceMonitor(
                    policy=detector_policy,
                    participant_count=len(participants),
                    run_id=self._result.manifest.run_id,
                    manifest_hash=self._result.manifest_hash,
                    node_id=local_key,
                    sink=self._event_sink,
                )
                self._divergence_monitor.start()
            self._consensus_telemetry = LiveConsensusTelemetry(
                local_public_key=local_key,
                participant_keys=tuple(sorted(participants)),
                seed=self._result.manifest.consensus_sketch.seed,
                receive=receive_consensus_sketch,
                publish=publish_consensus_sketch,
                on_distance=self._record_consensus,
                size=self._result.manifest.consensus_sketch.size,
            )
            self._engine = GossipEngine(
                local_public_key=local_key,
                round_count=self._result.manifest.num_rounds,
                scheduler=PeerScheduler(
                    self._result.manifest.participants,
                    seed=self._result.manifest.peer_scheduler_seed,
                ),
                algorithm=self._training.algorithm,
                redact_failures=self._result.manifest.privacy is not None,
                transport=pair_transport,
                commit_callback=self._prepare_commit,
                confirm_callback=self._confirm_commit,
                transport_limits=self._result.manifest.transport,
                failure_broadcaster=pair_transport,
                consensus_publisher=self._consensus_telemetry,
                evaluation_interval=self._training.evaluation_interval,
                metrics_publisher=self._training.metrics_publisher,
                start_round=start_round,
            )
            await self._start_metrics()
            await self._consensus_telemetry.start()
            commits = await self._engine.run()
            if commits:
                await self._complete_consensus(commits[-1].round_id)
            async with self._terminal_lock:
                if self._remote_failure is not None:
                    raise self._remote_failure
                write_task = asyncio.create_task(
                    asyncio.to_thread(
                        self._training.run_store.record_terminal,
                        "complete",
                        {"committed_rounds": self._result.manifest.num_rounds},
                    )
                )
                try:
                    await asyncio.shield(write_task)
                except asyncio.CancelledError:
                    await write_task
                self._state = NodeState.COMPLETE
            return commits
        except asyncio.CancelledError as error:
            self._state = NodeState.FAILED
            failure = self._remote_failure or error
            await self._record_terminal_failure(
                initialized, result="failed", error=failure
            )
            if self._remote_failure is not None:
                self._log_run_failed(
                    type(self._remote_failure).__name__,
                    self._failure_message(self._remote_failure),
                )
                raise self._remote_failure from error
            self._log_run_failed("NodeStopped", NODE_STOPPED)
            raise
        except Exception as error:
            self._state = NodeState.FAILED
            await self._record_terminal_failure(
                initialized, result="failed", error=error
            )
            raise
        finally:
            if self._run_task is run_task:
                self._run_task = None
            await self._cleanup()

    async def stop(self) -> None:
        if self._state is NodeState.STOPPED:
            return
        task = self._run_task
        try:
            if (
                self._state is NodeState.RUNNING
                and task is not None
                and task is not asyncio.current_task()
            ):
                await _cancel_and_wait(task)
        finally:
            # Shut down even if stop itself is cancelled; the cancellation then
            # propagates once the node has stopped.
            try:
                await self._stop_control_monitor()
                if self._state is not NodeState.CREATED:
                    await self._formation.stop()
            finally:
                await self._stop_event_delivery()
                self._state = NodeState.STOPPED

    async def _start_formation(self) -> None:
        if self._state is not NodeState.CREATED:
            raise NodeRuntimeError(f"cannot form node from {self._state}")
        self._state = NodeState.FORMING
        try:
            await self._formation.start()
        except BaseException:
            self._state = NodeState.FAILED
            raise

    async def _fail(self) -> None:
        self._state = NodeState.FAILED
        await self._formation.stop()

    async def _start_metrics(self) -> None:
        if self._training is not None and self._training.metrics_publisher is not None:
            await self._training.metrics_publisher.start()

    async def _create_pair_transport(self, *, metadata_root: Path) -> AXLPairTransport:
        assert self._result is not None
        participants = frozenset(
            participant.public_key for participant in self._result.manifest.participants
        )
        services = self._formation.services
        return await asyncio.to_thread(
            AXLPairTransport,
            sender=services.sender,
            receiver=services.receiver,
            transfer_manager=services.transfer_manager,
            metadata_root=metadata_root,
            participant_keys=participants,
        )

    def _create_failure_broadcaster(self) -> AXLFailureBroadcaster:
        assert self._result is not None
        participants = frozenset(
            participant.public_key for participant in self._result.manifest.participants
        )
        return AXLFailureBroadcaster(
            sender=self._formation.services.sender,
            participant_keys=participants,
        )

    def _failure_dependencies(self) -> tuple[RunStore, Path]:
        if self._training is not None:
            return self._training.run_store, self._training.artifact_root
        if self._failure is not None:
            return self._failure.run_store, self._failure.artifact_root
        raise NodeRuntimeError("failure persistence is not configured")

    def _initialize_run_store(self, run_store: RunStore) -> None:
        """Record the formed manifest and keep the initial checkpoint.

        A public run keeps the checkpoint so a resume, even one before round 0
        committed, can load it; private runs are never resumed.
        """
        assert self._result is not None
        manifest = self._result.manifest
        run_store.initialize(manifest)
        if manifest.privacy is None:
            run_store.retain_initial_checkpoint(
                self._result.checkpoint_path, manifest.initial_checkpoint_hash
            )

    async def _monitor_run_failures(self) -> None:
        services = self._formation.services
        while self._state in {NodeState.READY, NodeState.RUNNING}:
            try:
                envelope = await services.receiver.receive(
                    MessageChannel.CONTROL,
                    timeout_seconds=0.1,
                )
            except TimeoutError:
                continue
            if envelope.message_type is not MessageType.RUN_FAILED:
                try:
                    await self._formation.answer_late_control(envelope)
                except Exception:
                    pass  # best-effort: a late formation message is never fatal
                continue
            try:
                failure = decode_run_failure(envelope.payload)
            except ValueError:
                continue
            error = PeerRunFailureError(
                f"peer {envelope.sender_public_key} failed at round "
                f"{failure.round_id}: {failure.error_type}: {failure.reason}"
            )
            async with self._terminal_lock:
                if self._state not in {NodeState.READY, NodeState.RUNNING}:
                    return
                self._remote_failure = error
                task = self._run_task
                if self._state is NodeState.RUNNING and task is not None:
                    task.cancel()
                    return
                self._state = NodeState.FAILED
                try:
                    run_store, _ = self._failure_dependencies()
                    assert self._result is not None
                    await asyncio.to_thread(self._initialize_run_store, run_store)
                    await asyncio.to_thread(
                        run_store.record_terminal,
                        "failed",
                        {
                            "error_type": type(error).__name__,
                            "error": self._failure_message(error),
                        },
                    )
                finally:
                    await self._cleanup()
            return

    async def _stop_control_monitor(self) -> None:
        task = self._control_task
        if task is None:
            return
        self._control_task = None
        if task is asyncio.current_task():
            return
        await _cancel_and_wait(task)

    async def _stop_metrics(self) -> None:
        if self._training is not None and self._training.metrics_publisher is not None:
            await self._training.metrics_publisher.stop()

    @property
    def pending_consensus_completion_tasks(self) -> int:
        """Late asynchronous barriers; zero is not proof native I/O threads stopped."""
        return sum(not task.done() for task in self._consensus_completion_tasks)

    def _observe_completion_task(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()
        self._consensus_completion_tasks.discard(task)

    async def _complete_consensus(self, final_round: int) -> None:
        training = self._training
        policy = training.consensus_completion if training is not None else None
        if policy is None:
            return
        telemetry = self._consensus_telemetry
        formed = self._result
        key = self._local_public_key
        if telemetry is None or formed is None or key is None:
            raise NodeRuntimeError("consensus completion dependencies unavailable")
        deadline = asyncio.get_running_loop().time() + policy.timeout_seconds
        self._consensus_completion_deadline = deadline
        local = await telemetry.wait_complete(final_round, deadline=deadline)
        participants = tuple(sorted(p.public_key for p in formed.manifest.participants))
        if (
            local.status != "complete"
            or not local.report_completed
            or local.dropped
            or tuple(sorted(local.received_member_keys)) != participants
        ):
            raise NodeRuntimeError(f"consensus completion incomplete: {local.status}")
        receipt = ConsensusCompletionReceipt(
            version=1,
            run_id=formed.manifest.run_id,
            manifest_hash=formed.manifest_hash,
            node_public_key=key,
            final_round=final_round,
            participant_keys=participants,
            received_member_keys=tuple(sorted(local.received_member_keys)),
            report_completed=True,
            dropped=0,
        )
        if asyncio.get_running_loop().time() >= deadline:
            raise NodeRuntimeError("consensus completion deadline expired")

        # wait_for/timeout_at can themselves wait forever if application code
        # catches cancellation. Keep the barrier as an owned, observed task and
        # bound only our wait; never turn a late result into run success.
        async def invoke_barrier() -> None:
            await policy.barrier(receipt, deadline)

        barrier = asyncio.create_task(invoke_barrier())
        self._consensus_completion_tasks.add(barrier)
        barrier.add_done_callback(self._observe_completion_task)
        try:
            done, _ = await asyncio.wait(
                {barrier},
                timeout=max(0.0, deadline - asyncio.get_running_loop().time()),
            )
        except BaseException:
            if not barrier.done():
                barrier.cancel()
            raise
        if barrier not in done:
            barrier.cancel()
            raise TimeoutError("consensus completion barrier deadline exceeded")
        barrier.result()
        if asyncio.get_running_loop().time() >= deadline or telemetry.dropped:
            raise NodeRuntimeError("consensus completion barrier expired or dropped")

    async def _stop_consensus(self) -> None:
        telemetry = self._consensus_telemetry
        if telemetry is None:
            return
        policy = (
            self._training.consensus_completion if self._training is not None else None
        )
        if policy is None:
            await telemetry.stop()
        else:
            deadline = getattr(
                self,
                "_consensus_completion_deadline",
                asyncio.get_running_loop().time(),
            )
            await telemetry.stop(deadline=deadline)
        if telemetry.dropped and self._result is not None:
            await asyncio.to_thread(
                emit_event,
                "consensus_telemetry_dropped",
                run_id=self._result.manifest.run_id,
                manifest_hash=self._result.manifest_hash,
                node_id=self._local_public_key,
                message_id="consensus-telemetry-dropped",
                dropped=telemetry.dropped,
                sink=self._event_sink,
            )

    def _log_run_failed(self, error_type: str, reason: str) -> None:
        """Log `run_failed` for a run stopped by a peer's failure or a stop signal.

        The engine logs it only when this node's own round fails, so without
        this `dromeus run` and `watch` would show no "run failed" line here.
        """
        if self._training is None or self._training.metrics_publisher is None:
            return
        round_id = 0 if self._engine is None else self._engine.current_round
        self._training.metrics_publisher.submit_failure(
            round_id=round_id, error_type=error_type, reason=reason
        )

    async def _record_terminal_failure(
        self, initialized: bool, *, result: str, error: BaseException
    ) -> None:
        if not initialized or self._training is None:
            return
        async with self._terminal_lock:
            try:
                await asyncio.to_thread(
                    self._training.run_store.record_terminal,
                    result,
                    {
                        "error_type": type(error).__name__,
                        "error": self._failure_message(error),
                    },
                )
            except Exception:
                pass

    async def _cleanup(self) -> None:
        """Run every shutdown step even when one fails.

        A failed step is logged as `cleanup_failed`. A cancellation or interrupt
        that arrives meanwhile is raised again once every step has run.
        """
        interrupted: BaseException | None = None
        for step, cleanup in (
            ("heartbeats", self._stop_heartbeats),
            ("control monitor", self._stop_control_monitor),
            ("consensus", self._stop_consensus),
            ("divergence", self._stop_divergence),
            ("metrics", self._stop_metrics),
            ("formation", self._formation.stop),
        ):
            try:
                await cleanup()
            except Exception as error:
                if self._event_sink is not None:
                    emit_event(
                        "cleanup_failed",
                        run_id=self._draft.run_id,
                        sink=self._event_sink,
                        step=step,
                        error=f"{type(error).__name__}: {error}"[:1024],
                    )
            except BaseException as error:
                interrupted = interrupted or error
        if interrupted is not None:
            raise interrupted

    async def _stop_heartbeats(self) -> None:
        task, self._heartbeats = self._heartbeats, None
        if task is not None:
            await _cancel_and_wait(task)

    async def _stop_event_delivery(self) -> None:
        if self._event_delivery is not None:
            await asyncio.to_thread(
                self._event_delivery.stop, timeout_seconds=_EVENT_DRAIN_SECONDS
            )

    async def _stop_divergence(self) -> None:
        monitor = self._divergence_monitor
        if monitor is not None:
            await asyncio.to_thread(monitor.stop)

    async def _record_consensus(self, distance: ConsensusObservation) -> None:
        if (
            self._training is None
            or self._result is None
            or self._local_public_key is None
        ):
            return
        manifest = self._result.manifest
        await asyncio.to_thread(
            append_record,
            self._event_sink,
            ConsensusObservationEvidence(
                run_id=manifest.run_id,
                manifest_hash=self._result.manifest_hash,
                node_id=self._local_public_key,
                message_id=f"consensus-observation-{distance.round_id}",
                round_id=distance.round_id,
                normalized_rms=distance.normalized_rms,
                absolute_rms_spread=distance.absolute_rms_spread,
                mean_sketch_norm=distance.mean_sketch_norm,
                denominator_degenerate=distance.denominator_degenerate,
                sketch_count=distance.sketch_count,
            ),
        )
        for member in distance.member_distances:
            if member.public_key == self._local_public_key:
                append_record(
                    self._event_sink,
                    NodeConsensusDistanceEvidence(
                        run_id=manifest.run_id,
                        manifest_hash=self._result.manifest_hash,
                        node_id=member.public_key,
                        message_id=f"node-consensus-distance-{distance.round_id}",
                        round_id=distance.round_id,
                        absolute_distance=member.absolute_distance,
                        normalized_distance=member.normalized_distance,
                        group_normalized_rms=distance.normalized_rms,
                        mean_sketch_norm=distance.mean_sketch_norm,
                        denominator_degenerate=distance.denominator_degenerate,
                        sketch_count=distance.sketch_count,
                    ),
                )
                break
        if self._divergence_monitor is not None:
            self._divergence_monitor.observe(distance)
        await asyncio.to_thread(
            self._training.run_store.record_consensus,
            round_id=distance.round_id,
            normalized_rms=distance.normalized_rms,
            sketch_count=distance.sketch_count,
        )

    def _prepare_commit(self, commit: RoundCommit) -> None:
        assert self._training is not None
        metrics: dict[str, object] = {"round_id": commit.round_id}
        if commit.local_loss is not None:
            metrics["local_loss"] = commit.local_loss
        if commit.error_feedback_residual_l2_norm is not None:
            metrics["error_feedback_residual_l2_norm"] = (
                commit.error_feedback_residual_l2_norm
            )
        if commit.error_feedback_signal_l2_norm is not None:
            metrics["error_feedback_signal_l2_norm"] = (
                commit.error_feedback_signal_l2_norm
            )
        if commit.error_feedback_residual_to_signal_ratio is not None:
            metrics["error_feedback_residual_to_signal_ratio"] = (
                commit.error_feedback_residual_to_signal_ratio
            )
        self._training.run_store.persist_prepared_commit(
            committed_round=commit.round_id,
            algorithm_state=self._training.algorithm.checkpoint_tensors(),
            state_checksum=commit.state_checksum,
            schedule={
                "round_id": commit.round_id,
                "peer": commit.peer_public_key,
            },
            metrics=metrics,
            transfer_diagnostics={
                "transfer_id": commit.transfer_id,
                "retries": commit.transfer_retries,
            },
        )

    def _confirm_commit(self, commit: RoundCommit) -> None:
        assert self._training is not None
        self._training.run_store.confirm_prepared_commit(
            committed_round=commit.round_id,
            state_checksum=commit.state_checksum,
        )
        if self._divergence_monitor is not None:
            self._divergence_monitor.advance(commit.round_id)

    def _ready(self, result: FormationResult) -> FormationResult:
        self._result = result
        self._state = NodeState.READY
        self._control_task = asyncio.create_task(
            self._monitor_run_failures(),
            name="dromeus-control-monitor",
        )
        return result
