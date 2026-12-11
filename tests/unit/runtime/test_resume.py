"""Group resume: a run stopped by one node's failure finishes after a restart.

Each test stops one node at a crash point, which stops the run for everyone,
then restarts all nodes on the same transports (so messages from the stopped
run are still queued) and checks that every node ends with the same state as
an uninterrupted run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from support.application_fixture import private_draft_values
from support.in_memory_transport import InMemoryNetwork, InMemoryTransport
from support.runtime_fakes import RuntimeTrainer
from support.sample_manifest import manifest_data, sealed_for, write_checkpoint

from dromeus.errors import ConfigError
from dromeus.gossip.peer_scheduler import PeerScheduler
from dromeus.manifests.models import DraftRunSpec, Participant, SealedManifest
from dromeus.membership.formation import FormationResult, create_invitation
from dromeus.persistence.archive import ArchiveState
from dromeus.persistence.run_store import JsonRecord, RunStore
from dromeus.protocol.codec import decode_envelope
from dromeus.protocol.models import MessageType, ResumeMessage
from dromeus.runtime import (
    FailureConfig,
    FormationRequest,
    NODE_STOPPED,
    InitiatorFormation,
    NodeRunResult,
    NodeRuntime,
    ParticipantFormation,
    ResumeFormation,
    TrainingConfig,
    _keeps_prepared_round,  # pyright: ignore[reportPrivateUsage]
    build_algorithm,
    stored_run_to_resume,
)
from dromeus.transport.interface import AsyncTransport, ReceivedBytes

NODES = 5
ROUNDS = 6
CRASH_ROUND = 2
CrashPoint = Literal["before_prepare", "after_prepare", "after_confirm"]
Outcome = NodeRunResult | BaseException


class SimulatedCrash(RuntimeError):
    """Stands in for a node process dying at a chosen point."""


class CrashingRunStore(RunStore):
    """Run store that fails once at one point of one round."""

    def __init__(self, root: Path, *, round_id: int, point: CrashPoint) -> None:
        super().__init__(root)
        self._round_id = round_id
        self._point = point

    def persist_prepared_commit(
        self,
        *,
        committed_round: int,
        algorithm_state: Mapping[str, np.ndarray],
        state_checksum: str,
        schedule: JsonRecord,
        metrics: JsonRecord | None = None,
        transfer_diagnostics: JsonRecord | None = None,
    ) -> ArchiveState:
        self._crash_at(committed_round, "before_prepare")
        state = super().persist_prepared_commit(
            committed_round=committed_round,
            algorithm_state=algorithm_state,
            state_checksum=state_checksum,
            schedule=schedule,
            metrics=metrics,
            transfer_diagnostics=transfer_diagnostics,
        )
        self._crash_at(committed_round, "after_prepare")
        return state

    def confirm_prepared_commit(
        self, *, committed_round: int, state_checksum: str
    ) -> ArchiveState:
        state = super().confirm_prepared_commit(
            committed_round=committed_round, state_checksum=state_checksum
        )
        self._crash_at(committed_round, "after_confirm")
        return state

    def _crash_at(self, round_id: int, point: CrashPoint) -> None:
        if round_id == self._round_id and point == self._point:
            raise SimulatedCrash(f"node stopped {point.replace('_', ' ')}")


def _draft() -> DraftRunSpec:
    data = SealedManifest.model_validate(manifest_data()).model_dump(mode="python")
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del data[field]
    data["num_nodes"] = NODES
    data["num_rounds"] = ROUNDS
    # All five nodes share one process, so a loaded CI runner can stall any of
    # them for a tenth of a second. Each transfer attempt gets half a second and
    # a few retries, and a pair round (training, run-store writes, exchange)
    # gets seconds: 0.05 s with one retry failed about one run in eight with
    # 30 copies of this module running at once. A failed node still stops the
    # others at once, through RUN_FAILED, not through these timeouts.
    data["transport"]["max_retries"] = 3
    data["transport"]["retry_timeout_seconds"] = 0.5
    data["transport"]["transfer_lifetime_seconds"] = 5.0
    return DraftRunSpec.model_validate(data)


class FailureRecorder:
    """Stands in for the metrics service; keeps the failures a node logs."""

    def __init__(self) -> None:
        self.failures: list[tuple[int, str, str]] = []
        self.rounds = 0

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    def submit(self, timing: object) -> bool:
        self.rounds += 1
        return True

    def submit_failure(self, *, round_id: int, error_type: str, reason: str) -> bool:
        self.failures.append((round_id, error_type, reason))
        return True


class Group:
    """Five in-memory nodes (an odd group, so one sits out each round)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.draft = _draft()
        self.manifest = SealedManifest.model_validate(manifest_data())
        network = InMemoryNetwork()
        self.transports = [
            InMemoryTransport(network=network, public_key=f"peer-{index}")
            for index in range(NODES)
        ]
        self.inboxes: list[AsyncTransport] = list(self.transports)
        self.checkpoint = root / "initial.safetensors"
        write_checkpoint(self.checkpoint)
        self.starts = 0
        self.publishers = [FailureRecorder() for _ in range(NODES)]

    def store_root(self, index: int) -> Path:
        return self.root / f"node-{index}" / "run-store"

    def store(self, index: int) -> RunStore:
        return RunStore(self.store_root(index))

    async def run(
        self,
        formations: Sequence[FormationRequest],
        stores: Sequence[RunStore] | None = None,
        *,
        broken: int | None = None,
    ) -> list[Outcome]:
        """Run every node; node `broken` fails while setting up training."""
        self.starts += 1
        stores = stores or [self.store(index) for index in range(NODES)]

        async def run_node(index: int) -> NodeRunResult:
            trainer = RuntimeTrainer()
            training = TrainingConfig(
                algorithm=build_algorithm(manifest=self.manifest, trainer=trainer),
                load_checkpoint=trainer.load_checkpoint,
                run_store=stores[index],
                artifact_root=self.root / f"node-{index}" / f"rounds-{self.starts}",
                metrics_publisher=self.publishers[index],  # type: ignore[arg-type]
            )
            runtime = NodeRuntime(
                transport=self.inboxes[index],
                draft=self.draft,
                environment=self.draft.environment,
                dataset=self.draft.dataset,
                artifact_root=self.root / f"node-{index}" / f"formation-{self.starts}",
                failure=FailureConfig(
                    run_store=RunStore(self.store_root(index)),
                    artifact_root=self.root / f"node-{index}" / "failure",
                ),
            )

            def build_training(_: FormationResult) -> TrainingConfig:
                if index == broken:
                    raise SimulatedCrash("node stopped setting up training")
                return training

            return await runtime.run_to_completion(
                formation=formations[index], training_factory=build_training
            )

        return await asyncio.wait_for(
            asyncio.gather(
                *(run_node(index) for index in range(NODES)), return_exceptions=True
            ),
            timeout=20.0,
        )

    async def start_fresh(
        self, stores: Sequence[RunStore] | None = None, *, broken: int | None = None
    ) -> list[Outcome]:
        invitation = create_invitation(
            draft=self.draft,
            initiator_public_key=await self.transports[0].local_public_key(),
        )
        formations: list[FormationRequest] = [
            InitiatorFormation(
                checkpoint_path=self.checkpoint,
                tensor_schema=self.manifest.tensor_schema,
            ),
            *(ParticipantFormation(invitation=invitation) for _ in range(NODES - 1)),
        ]
        return await self.run(formations, stores, broken=broken)

    async def resume(self) -> list[Outcome]:
        return await self.run([ResumeFormation(timeout_seconds=5.0)] * NODES)

    def final_checksums(self) -> list[str | None]:
        states = [self.store(index).load_state() for index in range(NODES)]
        for state in states:
            assert state.terminal is not None
            assert state.terminal.result == "complete"
            assert state.committed_round == ROUNDS - 1
            assert state.prepared_commit is None
        return [state.state_checksum for state in states]


def _crash_node(*, solo: bool) -> int:
    """A node that is paired (or sits out) in the crash round."""
    participants = tuple(
        Participant(public_key=f"peer-{index}", node_index=index)
        for index in range(NODES)
    )
    pairing = PeerScheduler(participants, seed=_draft().peer_scheduler_seed).schedule(
        CRASH_ROUND
    )
    for index in range(NODES):
        if (pairing.peer_for(f"peer-{index}") is None) == solo:
            return index
    raise AssertionError("no such node in the crash round")


@pytest.fixture(scope="module")
def reference_checksums(tmp_path_factory: pytest.TempPathFactory) -> list[str | None]:
    group = Group(tmp_path_factory.mktemp("reference"))
    outcomes = asyncio.run(group.start_fresh())
    assert all(isinstance(outcome, NodeRunResult) for outcome in outcomes), outcomes
    return group.final_checksums()


@pytest.mark.parametrize(
    ("point", "solo"),
    [
        ("before_prepare", False),
        ("after_prepare", False),
        ("after_confirm", False),
        ("after_prepare", True),
    ],
)
def test_group_resumes_after_a_node_stops(
    tmp_path: Path,
    reference_checksums: list[str | None],
    point: CrashPoint,
    solo: bool,
) -> None:
    group = Group(tmp_path)
    victim = _crash_node(solo=solo)
    stores = [
        CrashingRunStore(group.store_root(index), round_id=CRASH_ROUND, point=point)
        if index == victim
        else group.store(index)
        for index in range(NODES)
    ]

    async def stop_then_resume() -> tuple[list[Outcome], list[Outcome]]:
        # One event loop: the in-memory queues keep the stopped run's messages.
        return await group.start_fresh(stores), await group.resume()

    stopped, resumed = asyncio.run(stop_then_resume())

    assert not any(isinstance(outcome, NodeRunResult) for outcome in stopped)
    assert isinstance(stopped[victim], SimulatedCrash)
    # Every node logs `run_failed`, so `dromeus run` and `watch` print
    # "run failed" on all of them, including those a peer's failure stopped.
    for index in range(NODES):
        if index != victim:
            assert group.publishers[index].failures, index

    assert all(isinstance(outcome, NodeRunResult) for outcome in resumed), resumed
    assert group.final_checksums() == reference_checksums
    for index in range(NODES):
        assert group.store(index).load_state().incarnation == 1


def test_a_stopped_node_logs_why_its_run_ended(tmp_path: Path) -> None:
    group = Group(tmp_path)

    async def stop_mid_run() -> None:
        run = asyncio.create_task(group.start_fresh())
        while not all(publisher.rounds for publisher in group.publishers):
            await asyncio.sleep(0.01)
        run.cancel()  # what Ctrl-C or SIGTERM does to `dromeus run`
        with pytest.raises(asyncio.CancelledError):
            await run

    asyncio.run(stop_mid_run())

    for publisher in group.publishers:
        assert publisher.failures, "a stopped node must log run_failed"
        _, error_type, reason = publisher.failures[-1]
        assert (error_type, reason) == ("NodeStopped", NODE_STOPPED) or (
            error_type == "PeerRunFailureError"
        )


def test_resume_refuses_a_completed_run(tmp_path: Path) -> None:
    group = Group(tmp_path)

    async def complete_then_resume() -> tuple[list[Outcome], list[Outcome]]:
        return await group.start_fresh(), await group.resume()

    completed, outcomes = asyncio.run(complete_then_resume())

    assert all(isinstance(outcome, NodeRunResult) for outcome in completed)
    assert all(isinstance(outcome, Exception) for outcome in outcomes)
    assert all("already complete" in str(outcome) for outcome in outcomes)


def test_resume_refuses_a_run_of_another_plan(tmp_path: Path) -> None:
    group = Group(tmp_path)
    store = group.store(0)
    store.initialize(
        SealedManifest.model_validate({**manifest_data(), "run_id": "other-run"})
    )

    outcomes = asyncio.run(group.resume())

    assert isinstance(outcomes[0], ConfigError)
    assert "different plan" in str(outcomes[0])


def test_node_that_failed_before_training_resumes(
    tmp_path: Path, reference_checksums: list[str | None]
) -> None:
    """It has no committed round, so the resume starts from the kept checkpoint."""
    group = Group(tmp_path)

    async def stop_then_resume() -> tuple[list[Outcome], list[Outcome]]:
        return await group.start_fresh(broken=1), await group.resume()

    stopped, resumed = asyncio.run(stop_then_resume())

    assert isinstance(stopped[1], SimulatedCrash)
    assert all(isinstance(outcome, NodeRunResult) for outcome in resumed), resumed
    assert group.final_checksums() == reference_checksums


def test_an_empty_or_unfinished_run_store_is_resumable(tmp_path: Path) -> None:
    draft = _draft()
    store = RunStore(tmp_path / "run-store")
    assert stored_run_to_resume(store, draft) is None

    manifest = sealed_for(draft)
    store.initialize(manifest)
    assert stored_run_to_resume(store, draft) == manifest
    store.record_terminal("failed", {"error": "peer failed"})
    assert stored_run_to_resume(store, draft) == manifest


@pytest.mark.parametrize("stored", ["other plan", "complete", "private"])
def test_run_store_that_cannot_be_resumed_is_refused(
    tmp_path: Path, stored: str
) -> None:
    draft = _draft()
    if stored == "private":
        draft = DraftRunSpec.model_validate(private_draft_values())
    store = RunStore(tmp_path / "run-store")
    if stored == "other plan":
        store.initialize(sealed_for(draft.model_copy(update={"run_id": "other-run"})))
    else:
        store.initialize(sealed_for(draft))
    if stored == "complete":
        store.record_terminal("complete")

    with pytest.raises(ConfigError) as refused:
        stored_run_to_resume(store, draft)

    expected = {
        "other plan": "of a different plan; use a new output_dir or run_id",
        "complete": "already complete; use a new output_dir",
        "private": "a private run, which cannot be resumed",
    }[stored]
    assert expected in str(refused.value)
    assert str(store.root) in str(refused.value)


class LossyResumeInbox:
    """Loses the first RESUME messages each member sends to this node."""

    def __init__(self, transport: InMemoryTransport, *, lose: int) -> None:
        self._transport = transport
        self._lose = lose
        self._seen: dict[str, int] = {}

    async def local_public_key(self) -> str:
        return await self._transport.local_public_key()

    async def send(self, destination: str, payload: bytes) -> None:
        await self._transport.send(destination, payload)

    async def recv(self, timeout_seconds: float) -> ReceivedBytes | None:
        while True:
            message = await self._transport.recv(timeout_seconds)
            if message is None or not self._lost(message):
                return message

    def _lost(self, message: ReceivedBytes) -> bool:
        try:
            envelope = decode_envelope(
                message.payload,
                authenticated_sender=message.sender_public_key,
                participant_keys=None,
            )
        except ValueError:
            return False
        if envelope.message_type is not MessageType.RESUME:
            return False
        seen = self._seen.get(message.sender_public_key, 0) + 1
        self._seen[message.sender_public_key] = seen
        return seen <= self._lose


def test_member_that_missed_every_resume_is_answered_late(
    tmp_path: Path, reference_checksums: list[str | None]
) -> None:
    """Members that already resumed still answer a member asking again."""
    group = Group(tmp_path)
    late = NODES - 1
    stores = [
        CrashingRunStore(
            group.store_root(index), round_id=CRASH_ROUND, point="after_prepare"
        )
        if index == _crash_node(solo=False)
        else group.store(index)
        for index in range(NODES)
    ]

    async def stop_then_resume() -> list[Outcome]:
        await group.start_fresh(stores)
        # Lose each member's first RESUME and its answer to our first request.
        group.inboxes[late] = LossyResumeInbox(group.transports[late], lose=2)
        return await group.resume()

    resumed = asyncio.run(stop_then_resume())

    assert all(isinstance(outcome, NodeRunResult) for outcome in resumed), resumed
    assert group.final_checksums() == reference_checksums


def _report(confirmed: int, prepared: int | None = None) -> ResumeMessage:
    return ResumeMessage(confirmed_round=confirmed, prepared_round=prepared)


@pytest.mark.parametrize(
    ("peer_report", "keep"),
    [
        (_report(1), False),  # peer never prepared round 2: both redo it
        (_report(1, 2), True),  # both prepared round 2
        (_report(2), True),  # peer confirmed round 2
        (_report(4), True),  # peer moved on past round 2
    ],
)
def test_prepared_round_is_kept_only_if_its_peer_reached_it(
    peer_report: ResumeMessage, keep: bool
) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    pairing = PeerScheduler(
        manifest.participants, seed=manifest.peer_scheduler_seed
    ).schedule(CRASH_ROUND)
    local = manifest.participants[0].public_key
    peer = pairing.peer_for(local)
    assert peer is not None

    assert (
        _keeps_prepared_round(manifest, local, CRASH_ROUND, {peer: peer_report}) is keep
    )
