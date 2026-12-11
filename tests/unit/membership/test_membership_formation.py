from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from support.application_fixture import application_draft
from support.in_memory_transport import (
    InMemoryNetwork,
    InMemoryTransport,
)
from support.runtime_fakes import RecordingInMemoryTransport
from support.sample_manifest import (
    FAST_RESEND_TRANSPORT,
    manifest_data,
    write_checkpoint,
)

from dromeus.manifests.canonical import canonical_hash, canonical_json
from dromeus.manifests.models import DraftRunSpec, SealedManifest, Tensor, TensorSchema
from dromeus.membership.formation import (
    FormationError,
    FormationProtocol,
    FormationResult,
    ReadyValidationError,
    create_invitation,
    seal_manifest,
    validate_ready,
)
from dromeus.protocol.codec import decode_envelope, encode_envelope, encode_message
from dromeus.protocol.models import JoinAccepted, MessageType, create_envelope
from dromeus.runtime import (
    NodeRuntime,
    NodeState,
)


def test_validate_ready_accepts_matching_environment() -> None:
    manifest = SealedManifest.model_validate(manifest_data())

    validate_ready(
        manifest=manifest,
        local_public_key="peer-0",
        environment=manifest.environment,
        dataset=manifest.dataset,
        checkpoint_hash=manifest.initial_checkpoint_hash,
    )


def test_environment_mismatch_prevents_ready() -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    environment = manifest.environment.model_copy(update={"axl_version": "2.0.0"})

    with pytest.raises(
        ReadyValidationError, match="environment fingerprint does not match manifest"
    ):
        validate_ready(
            manifest=manifest,
            local_public_key="peer-0",
            environment=environment,
            dataset=manifest.dataset,
            checkpoint_hash=manifest.initial_checkpoint_hash,
        )


def test_sealing_assigns_deterministic_indices_for_eight_members() -> None:
    base = SealedManifest.model_validate(manifest_data())
    draft_data = base.model_dump(mode="python")
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del draft_data[field]
    draft_data.update(num_nodes=8)
    draft = DraftRunSpec.model_validate(draft_data)
    keys = {f"peer-{index}" for index in range(8)}

    invitation = create_invitation(
        draft=draft,
        initiator_public_key="peer-0",
    )
    manifest = seal_manifest(
        draft=draft,
        participant_keys=keys,
        initial_checkpoint_hash=base.initial_checkpoint_hash,
        tensor_schema=base.tensor_schema,
    )

    assert invitation.expected_participant_count == 8
    assert [participant.node_index for participant in manifest.participants] == list(
        range(8)
    )
    assert [participant.public_key for participant in manifest.participants] == sorted(
        keys
    )


def test_in_memory_transport_and_formation(tmp_path: Path) -> None:
    asyncio.run(_test_in_memory_transport_and_formation(tmp_path))


async def _test_in_memory_transport_and_formation(tmp_path: Path) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    draft_data = manifest.model_dump(mode="python")
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del draft_data[field]
    # The fifth node is never admitted: it fails at the formation deadline,
    # transfer lifetime x num_nodes = 4 s, long enough for a paused CI runner.
    draft_data["transport"].update(FAST_RESEND_TRANSPORT, transfer_lifetime_seconds=1.0)
    draft = DraftRunSpec.model_validate(draft_data)
    network = InMemoryNetwork()
    transports: list[InMemoryTransport] = []
    nodes: list[NodeRuntime] = []
    for index in range(5):
        transport = InMemoryTransport(network=network, public_key=f"peer-{index}")
        transports.append(transport)
        node = NodeRuntime(
            transport=transport,
            draft=draft,
            environment=manifest.environment,
            dataset=manifest.dataset,
            artifact_root=tmp_path / f"artifacts-{index}",
        )
        nodes.append(node)
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    invitation = create_invitation(
        draft=draft,
        initiator_public_key=await transports[0].local_public_key(),
    )
    tasks: list[asyncio.Task[FormationResult]] = [
        asyncio.create_task(
            nodes[0].initiate(
                checkpoint_path=checkpoint,
                tensor_schema=manifest.tensor_schema,
            )
        )
    ]
    tasks.extend(
        asyncio.create_task(node.join(invitation=invitation)) for node in nodes[1:]
    )
    outcomes = list(
        await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True), timeout=30.0
        )
    )
    results = [outcome for outcome in outcomes if isinstance(outcome, FormationResult)]
    failures = [outcome for outcome in outcomes if isinstance(outcome, FormationError)]
    assert len(results) == 4
    assert len(failures) == 1
    assert sum(node.state is NodeState.READY for node in nodes) == 4
    assert sum(node.state is NodeState.FAILED for node in nodes) == 1
    hashes = {result.manifest_hash for result in results}
    assert len(hashes) == 1
    for result in results:
        assert result.checkpoint_path.read_bytes() == checkpoint.read_bytes()
    for node in nodes:
        await node.stop()
        assert node.state is NodeState.STOPPED


def test_in_memory_transport_and_eight_member_formation(tmp_path: Path) -> None:
    asyncio.run(_test_in_memory_transport_and_eight_member_formation(tmp_path))


async def _test_in_memory_transport_and_eight_member_formation(
    tmp_path: Path,
) -> None:
    base = SealedManifest.model_validate(manifest_data())
    draft_data = base.model_dump(mode="python")
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del draft_data[field]
    draft_data.update(num_nodes=8)
    draft_data["transport"].update(FAST_RESEND_TRANSPORT)
    draft = DraftRunSpec.model_validate(draft_data)
    network = InMemoryNetwork()
    transports = [
        InMemoryTransport(network=network, public_key=f"peer-{index}")
        for index in range(8)
    ]
    nodes = [
        NodeRuntime(
            transport=transport,
            draft=draft,
            environment=base.environment,
            dataset=draft.dataset,
            artifact_root=tmp_path / f"artifacts-{index}",
        )
        for index, transport in enumerate(transports)
    ]
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    invitation = create_invitation(
        draft=draft,
        initiator_public_key=await transports[0].local_public_key(),
    )
    tasks: list[asyncio.Task[FormationResult]] = [
        asyncio.create_task(
            nodes[0].initiate(
                checkpoint_path=checkpoint,
                tensor_schema=base.tensor_schema,
            )
        )
    ]
    tasks.extend(
        asyncio.create_task(node.join(invitation=invitation)) for node in nodes[1:]
    )
    outcomes = await asyncio.wait_for(
        asyncio.gather(*tasks, return_exceptions=True),
        timeout=30.0,
    )
    results = [outcome for outcome in outcomes if isinstance(outcome, FormationResult)]
    assert len(results) == 8
    assert all(node.state is NodeState.READY for node in nodes)
    assert len({result.manifest_hash for result in results}) == 1
    assert all(
        result.manifest.participants == results[0].manifest.participants
        for result in results
    )
    for node in nodes:
        await node.stop()


@pytest.mark.parametrize("recompute_hash", [False, True])
def test_altered_sealed_policy_never_reaches_ready(
    tmp_path: Path, recompute_hash: bool
) -> None:
    draft = application_draft()
    schema = TensorSchema(tensors=(Tensor(name="weight", dtype="float32", shape=(1,)),))
    sealed = seal_manifest(
        draft=draft,
        participant_keys={f"peer-{rank}" for rank in range(4)},
        initial_checkpoint_hash="a" * 64,
        tensor_schema=schema,
    )
    data = sealed.model_dump(mode="python")
    data["algorithm_config"]["beta"] = 0.9
    if recompute_hash:
        other = DraftRunSpec.model_validate(
            {name: data[name] for name in DraftRunSpec.model_fields}
        )
        data["draft_hash"] = canonical_hash(other)
    altered = SealedManifest.model_validate(data)
    network = InMemoryNetwork()
    initiator = InMemoryTransport(network=network, public_key="peer-0")
    transport = RecordingInMemoryTransport(network=network, public_key="peer-1")
    participant = FormationProtocol(
        transport=transport,
        draft=draft,
        environment=draft.environment,
        dataset=draft.dataset,
        transport_limits=draft.transport,
        artifact_root=tmp_path,
        local_tensor_schema=schema,
    )
    invitation = create_invitation(
        draft=draft, initiator_public_key="peer-0"
    )

    async def run() -> None:
        await participant.start()
        try:
            for message_type, payload in (
                (
                    MessageType.JOIN_ACCEPTED,
                    encode_message(JoinAccepted(draft_hash=canonical_hash(draft))),
                ),
                (MessageType.MANIFEST_SEALED, canonical_json(altered)),
            ):
                await initiator.send(
                    "peer-1",
                    encode_envelope(
                        create_envelope(
                            message_type=message_type,
                            message_id=f"altered-{message_type.value}",
                            run_id=draft.run_id,
                            manifest_hash="0" * 64,
                            sender_public_key="peer-0",
                            algorithm_id=draft.algorithm_id,
                            payload=payload,
                        )
                    ),
                )
            with pytest.raises(FormationError, match="plan"):
                await asyncio.wait_for(
                    participant.join(invitation=invitation), timeout=2
                )
        finally:
            await participant.stop()

    asyncio.run(run())
    sent = [
        decode_envelope(
            payload, authenticated_sender="peer-1", participant_keys=None
        ).message_type
        for _, payload in transport.sent_payloads
    ]
    assert MessageType.JOIN_REQUEST in sent
    assert MessageType.READY not in sent
    assert not list(tmp_path.rglob("*.safetensors"))


def _small_draft() -> tuple[SealedManifest, DraftRunSpec]:
    manifest = SealedManifest.model_validate(manifest_data())
    draft_data = manifest.model_dump(mode="python")
    for field in ("draft_hash", "participants", "initial_checkpoint_hash", "tensor_schema"):
        del draft_data[field]
    draft_data["transport"].update(FAST_RESEND_TRANSPORT)
    return manifest, DraftRunSpec.model_validate(draft_data)


def _runtimes(
    tmp_path: Path, manifest: SealedManifest, draft: DraftRunSpec, count: int
) -> list[NodeRuntime]:
    network = InMemoryNetwork()
    return [
        NodeRuntime(
            transport=InMemoryTransport(network=network, public_key=f"peer-{index}"),
            draft=draft,
            environment=manifest.environment,
            dataset=manifest.dataset,
            artifact_root=tmp_path / f"artifacts-{index}",
        )
        for index in range(count)
    ]


def test_initiator_refuses_to_wait_past_the_enrollment_window(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    manifest, draft = _small_draft()
    assert draft.num_nodes > 2
    nodes = _runtimes(tmp_path, manifest, draft, 2)
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    expires_at = datetime.now(UTC) + timedelta(seconds=0.5)
    invitation = create_invitation(
        draft=draft,
        initiator_public_key="peer-0",
        enrollment_expires_at=expires_at,
    )

    async def scenario() -> None:
        joiner = asyncio.create_task(nodes[1].join(invitation=invitation))
        try:
            with pytest.raises(
                FormationError,
                match=f"joining closed .* with 2 of {draft.num_nodes}",
            ):
                await asyncio.wait_for(
                    nodes[0].initiate(
                        checkpoint_path=checkpoint,
                        tensor_schema=manifest.tensor_schema,
                        enrollment_expires_at=expires_at,
                    ),
                    timeout=5,
                )
        finally:
            joiner.cancel()
            await asyncio.gather(joiner, return_exceptions=True)

    asyncio.run(scenario())


def test_full_group_forms_inside_the_enrollment_window(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta

    manifest, draft = _small_draft()
    nodes = _runtimes(tmp_path, manifest, draft, draft.num_nodes)
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    expires_at = datetime.now(UTC) + timedelta(seconds=30)
    invitation = create_invitation(
        draft=draft,
        initiator_public_key="peer-0",
        enrollment_expires_at=expires_at,
    )

    async def scenario() -> list[FormationResult]:
        initiator = nodes[0].initiate(
            checkpoint_path=checkpoint,
            tensor_schema=manifest.tensor_schema,
            enrollment_expires_at=expires_at,
        )
        joins = [node.join(invitation=invitation) for node in nodes[1:]]
        return await asyncio.wait_for(asyncio.gather(initiator, *joins), timeout=10)

    results = asyncio.run(scenario())

    assert len({result.manifest_hash for result in results}) == 1


@pytest.mark.parametrize("join_timeout_seconds", [None, 5.0])
def test_group_waits_join_timeout_for_late_participants(
    tmp_path: Path, join_timeout_seconds: float | None
) -> None:
    """People start their nodes by hand once they have the invitation, so a
    late participant must not make the initiator or an early joiner give up."""
    manifest, draft = _small_draft()
    transport = draft.transport.model_copy(update={"transfer_lifetime_seconds": 0.1})
    draft = draft.model_copy(update={"transport": transport})
    nodes = _runtimes(tmp_path, manifest, draft, draft.num_nodes)
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    invitation = create_invitation(draft=draft, initiator_public_key="peer-0")
    formation_timeout = max(
        transport.retry_timeout_seconds * (transport.max_retries + 4),
        0.1 * draft.num_nodes,
    )

    async def late_join(node: NodeRuntime) -> FormationResult:
        await asyncio.sleep(formation_timeout + 0.5)
        return await node.join(
            invitation=invitation, join_timeout_seconds=join_timeout_seconds
        )

    async def scenario() -> list[FormationResult]:
        initiator = nodes[0].initiate(
            checkpoint_path=checkpoint,
            tensor_schema=manifest.tensor_schema,
            join_timeout_seconds=join_timeout_seconds,
        )
        early = nodes[1].join(
            invitation=invitation, join_timeout_seconds=join_timeout_seconds
        )
        late = [late_join(node) for node in nodes[2:]]
        tasks = [asyncio.ensure_future(step) for step in (initiator, early, *late)]
        try:
            return await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    if join_timeout_seconds is None:
        with pytest.raises(FormationError, match="formation control deadline"):
            asyncio.run(scenario())
    else:
        results = asyncio.run(scenario())
        assert len({result.manifest_hash for result in results}) == 1


class _LosingFirstTransport(InMemoryTransport):
    """Drops the first message of each chosen type to each destination."""

    def __init__(
        self, *, network: InMemoryNetwork, public_key: str, lose: set[MessageType]
    ) -> None:
        super().__init__(network=network, public_key=public_key)
        self._lose = lose
        self.lost: list[tuple[str, MessageType]] = []

    async def send(self, destination: str, payload: bytes) -> None:
        envelope = decode_envelope(
            payload,
            authenticated_sender=await self.local_public_key(),
            participant_keys=None,
            max_payload_bytes=len(payload),
        )
        key = (destination, envelope.message_type)
        if envelope.message_type in self._lose and key not in self.lost:
            self.lost.append(key)
            return
        await super().send(destination, payload)


@pytest.mark.parametrize(
    "lose",
    [
        {MessageType.JOIN_REQUEST},
        {MessageType.JOIN_ACCEPTED},
        {MessageType.MANIFEST_SEALED},
        {MessageType.READY},
        {MessageType.START},
        {MessageType.START_ACK},
        {
            MessageType.JOIN_REQUEST,
            MessageType.MANIFEST_SEALED,
            MessageType.READY,
            MessageType.START_ACK,
        },
    ],
    ids=lambda lose: "+".join(sorted(str(kind) for kind in lose)),
)
def test_formation_survives_lost_control_messages(
    tmp_path: Path, lose: set[MessageType]
) -> None:
    """AXL delivery is best-effort: every handshake step resends until answered."""
    asyncio.run(_form_with_losses(tmp_path, lose))


async def _form_with_losses(tmp_path: Path, lose: set[MessageType]) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    draft_data = manifest.model_dump(mode="python")
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del draft_data[field]
    draft_data["transport"].update(FAST_RESEND_TRANSPORT)
    draft = DraftRunSpec.model_validate(draft_data)
    network = InMemoryNetwork()
    transports = [
        _LosingFirstTransport(network=network, public_key=f"peer-{index}", lose=lose)
        for index in range(draft.num_nodes)
    ]
    nodes = [
        NodeRuntime(
            transport=transport,
            draft=draft,
            environment=manifest.environment,
            dataset=manifest.dataset,
            artifact_root=tmp_path / f"artifacts-{index}",
        )
        for index, transport in enumerate(transports)
    ]
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    invitation = create_invitation(
        draft=draft,
        initiator_public_key="peer-0",
    )
    tasks = [
        asyncio.create_task(
            nodes[0].initiate(
                checkpoint_path=checkpoint,
                tensor_schema=manifest.tensor_schema,
            )
        ),
        *(asyncio.create_task(node.join(invitation=invitation)) for node in nodes[1:]),
    ]
    try:
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=10.0)
        assert len({result.manifest_hash for result in results}) == 1
        assert all(node.state is NodeState.READY for node in nodes)
        assert any(transport.lost for transport in transports)
    finally:
        for node in nodes:
            await node.stop()


class _SlowToLastPeerTransport(InMemoryTransport):
    """Holds the initiator's transfer start to one participant for a while."""

    def __init__(
        self, *, network: InMemoryNetwork, public_key: str, slow_peer: str, delay: float
    ) -> None:
        super().__init__(network=network, public_key=public_key)
        self._slow_peer = slow_peer
        self._delay = delay

    async def send(self, destination: str, payload: bytes) -> None:
        if destination == self._slow_peer:
            envelope = decode_envelope(
                payload,
                authenticated_sender=await self.local_public_key(),
                participant_keys=None,
                max_payload_bytes=len(payload),
            )
            if envelope.message_type is MessageType.TRANSFER_BEGIN:
                await asyncio.sleep(self._delay)
        await super().send(destination, payload)


def test_resent_ready_messages_do_not_stall_checkpoint_delivery(
    tmp_path: Path,
) -> None:
    """Participants that have the checkpoint resend READY while the initiator
    still sends it to the others. Unread, those messages filled the control
    queue, the receiver stopped, and the last checkpoint's acknowledgments
    never arrived (8-node rehearsal, 2026-12-07)."""
    asyncio.run(_form_with_a_slow_last_checkpoint(tmp_path))


async def _form_with_a_slow_last_checkpoint(tmp_path: Path) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    draft_data = manifest.model_dump(mode="python")
    for field in ("draft_hash", "participants", "initial_checkpoint_hash", "tensor_schema"):
        del draft_data[field]
    draft_data.update(num_nodes=8)
    # Fast READY resends against a slow last checkpoint, with room for that
    # checkpoint inside the formation deadline.
    draft_data["transport"].update(
        max_retries=1, retry_timeout_seconds=0.05, transfer_lifetime_seconds=2.0
    )
    draft = DraftRunSpec.model_validate(draft_data)
    network = InMemoryNetwork()
    transports: list[InMemoryTransport] = [
        _SlowToLastPeerTransport(
            network=network, public_key="peer-0", slow_peer="peer-7", delay=1.5
        ),
        *(
            InMemoryTransport(network=network, public_key=f"peer-{index}")
            for index in range(1, 8)
        ),
    ]
    nodes = [
        NodeRuntime(
            transport=transport,
            draft=draft,
            environment=manifest.environment,
            dataset=manifest.dataset,
            artifact_root=tmp_path / f"artifacts-{index}",
        )
        for index, transport in enumerate(transports)
    ]
    checkpoint = tmp_path / "checkpoint.safetensors"
    write_checkpoint(checkpoint)
    invitation = create_invitation(draft=draft, initiator_public_key="peer-0")
    tasks = [
        asyncio.create_task(
            nodes[0].initiate(
                checkpoint_path=checkpoint, tensor_schema=manifest.tensor_schema
            )
        ),
        *(asyncio.create_task(node.join(invitation=invitation)) for node in nodes[1:]),
    ]
    try:
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=15.0)
        assert len({result.manifest_hash for result in results}) == 1
        assert all(node.state is NodeState.READY for node in nodes)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for node in nodes:
            await node.stop()
