"""Membership formation protocol."""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

from dromeus.errors import FormationError
from dromeus.manifests.canonical import (
    canonical_hash,
    canonical_json,
    file_sha256,
    parse_sealed_json,
    validate_sealed_draft,
)
from dromeus.manifests.models import (
    ApplicationTaskContract,
    DraftRunSpec,
    EnvironmentFingerprint,
    Invitation,
    Participant,
    PublicKey,
    SealedManifest,
    Sha256,
    TensorSchema,
    TransportLimits,
)
from dromeus.protocol.codec import decode_message, encode_message
from dromeus.protocol.models import (
    Envelope,
    Incarnation,
    JoinAccepted,
    JoinRequest,
    MessageId,
    MessageType,
    ReadyMessage,
    ResumeMessage,
    StartMessage,
)
from dromeus.telemetry.events import EventSink, append_record
from dromeus.telemetry.lifecycle import (
    FormationCompletedRecord,
    FormationFailedRecord,
    FormationStartedRecord,
    ResumeStartedRecord,
)
from dromeus.transport.envelope_sender import UNSEALED_MANIFEST_HASH, EnvelopeSender
from dromeus.transport.interface import AsyncTransport
from dromeus.transport.outbound_scheduler import OutboundScheduler, Priority
from dromeus.transport.receiver import MessageChannel, Receiver, ReceiverPolicy
from dromeus.transport.transfer import TransferError, TransferManager


class ReadyValidationError(FormationError, ValueError):
    """The local node cannot enter the READY barrier."""


def validate_ready(
    *,
    manifest: SealedManifest,
    local_public_key: PublicKey,
    environment: EnvironmentFingerprint,
    dataset: ApplicationTaskContract,
    checkpoint_hash: Sha256,
    local_tensor_schema: TensorSchema | None = None,
) -> None:
    if local_public_key not in {
        participant.public_key for participant in manifest.participants
    }:
        raise ReadyValidationError("local public key is not a sealed participant")
    if environment != manifest.environment:
        raise ReadyValidationError("environment fingerprint does not match manifest")
    if dataset != manifest.dataset:
        raise ReadyValidationError("dataset contract does not match manifest")
    if checkpoint_hash != manifest.initial_checkpoint_hash:
        raise ReadyValidationError("checkpoint hash does not match manifest")
    if (
        local_tensor_schema is not None
        and local_tensor_schema != manifest.tensor_schema
    ):
        raise ReadyValidationError("local model tensor schema does not match manifest")
    try:
        validate_sealed_draft(manifest)
    except ValueError as error:
        raise ReadyValidationError(str(error)) from error


def create_invitation(
    *,
    draft: DraftRunSpec,
    initiator_public_key: PublicKey,
    enrollment_expires_at: datetime | None = None,
) -> Invitation:
    return Invitation(
        run_id=draft.run_id,
        initiator_public_key=initiator_public_key,
        draft_hash=canonical_hash(draft),
        expected_participant_count=draft.num_nodes,
        enrollment_expires_at=enrollment_expires_at,
    )


def seal_manifest(
    *,
    draft: DraftRunSpec,
    participant_keys: set[PublicKey],
    initial_checkpoint_hash: Sha256,
    tensor_schema: TensorSchema,
) -> SealedManifest:
    expected_count = draft.num_nodes
    if len(participant_keys) != expected_count:
        raise FormationError("participant key count does not match declared membership")
    ordered_keys = tuple(sorted(participant_keys))
    participants = tuple(
        Participant(public_key=public_key, node_index=node_index)
        for node_index, public_key in enumerate(ordered_keys)
    )
    data = draft.model_dump(mode="python")
    data.update(
        {
            "draft_hash": canonical_hash(draft),
            "participants": participants,
            "initial_checkpoint_hash": initial_checkpoint_hash,
            "tensor_schema": tensor_schema,
        }
    )
    return SealedManifest.model_validate(data)


@dataclass(frozen=True)
class FormationResult:
    manifest: SealedManifest
    manifest_hash: Sha256
    checkpoint_path: Path


@dataclass(frozen=True, slots=True)
class FormationServices:
    """Validated services retained for post-formation runtime work."""

    receiver: Receiver
    sender: EnvelopeSender
    transfer_manager: TransferManager


class FormationProtocol:
    """End-to-end fixed-membership formation over receiver/sender/transfer."""

    def __init__(
        self,
        *,
        transport: AsyncTransport,
        draft: DraftRunSpec,
        environment: EnvironmentFingerprint,
        dataset: ApplicationTaskContract,
        transport_limits: TransportLimits,
        artifact_root: Path,
        local_tensor_schema: TensorSchema | None = None,
        event_sink: EventSink | None = None,
    ) -> None:
        self._transport = transport
        self._draft = draft
        self._environment = environment
        self._dataset = dataset
        self._local_tensor_schema = local_tensor_schema
        self._transport_limits = transport_limits
        self._artifact_root = artifact_root
        self._event_sink = event_sink
        self._receiver = Receiver(
            transport,
            ReceiverPolicy(
                run_id=draft.run_id,
                algorithm_id=draft.algorithm_id,
                max_payload_bytes=transport_limits.message_payload_limit,
            ),
            event_sink=event_sink,
        )
        self._scheduler = OutboundScheduler(
            transport,
            per_peer_in_flight=transport_limits.effective_window_size,
        )
        self._transfer_manager: TransferManager | None = None
        self._sealed_sender: EnvelopeSender | None = None
        self._formation_complete = False
        self._message_numbers = itertools.count()
        # A participant's own key, initiator and manifest hash, to re-acknowledge
        # a START the initiator resends after this node has left formation.
        self._started: tuple[PublicKey, PublicKey, Sha256] | None = None
        # This node's RESUME report, to answer members that resume after it.
        self._resume_report: ResumeMessage | None = None

    @property
    def services(self) -> FormationServices:
        """Return transport services after sealed formation completes."""
        if (
            not self._formation_complete
            or self._transfer_manager is None
            or self._sealed_sender is None
        ):
            raise FormationError("formation has not completed")
        return FormationServices(
            receiver=self._receiver,
            sender=self._sealed_sender,
            transfer_manager=self._transfer_manager,
        )

    async def start(self) -> None:
        await self._receiver.start()
        await self._scheduler.start()

    async def stop(self) -> None:
        self._formation_complete = False
        if self._transfer_manager is not None:
            await self._transfer_manager.stop()
        await self._scheduler.stop()
        await self._receiver.stop()

    async def initiate(
        self,
        *,
        checkpoint_path: Path,
        tensor_schema: TensorSchema,
        enrollment_expires_at: datetime | None = None,
        join_timeout_seconds: float | None = None,
    ) -> FormationResult:
        """Admit joins until the group is full; refuse joins after enrollment closes.

        ``join_timeout_seconds`` extends how long to wait for each next join,
        since people start their nodes by hand once they have the invitation.
        """
        local_key = await self._transport.local_public_key()
        append_record(
            self._event_sink,
            FormationStartedRecord(
                run_id=self._draft.run_id, node_id=local_key, role="initiator"
            ),
        )
        invitation = create_invitation(
            draft=self._draft,
            initiator_public_key=local_key,
            enrollment_expires_at=enrollment_expires_at,
        )
        participant_keys = {local_key}
        participant_count = self._draft.num_nodes
        while len(participant_keys) < participant_count:
            envelope = await self._next_join(
                enrollment_expires_at,
                joined=len(participant_keys),
                timeout_seconds=self._enrollment_timeout_seconds(join_timeout_seconds),
            )
            if envelope.message_type is not MessageType.JOIN_REQUEST:
                continue
            join = decode_message(
                envelope.payload,
                JoinRequest,
                max_bytes=self._transport_limits.max_payload_bytes,
            )
            if join.draft_hash != invitation.draft_hash:
                continue
            # A repeated request means our acceptance was lost: accept again.
            participant_keys.add(envelope.sender_public_key)
            await self._send_join_accepted(
                envelope.sender_public_key, invitation.draft_hash
            )
        checkpoint_hash = file_sha256(checkpoint_path)
        manifest = seal_manifest(
            draft=self._draft,
            participant_keys=participant_keys,
            initial_checkpoint_hash=checkpoint_hash,
            tensor_schema=tensor_schema,
        )
        manifest_hash = canonical_hash(manifest)
        self._receiver.configure_sealed_run(
            participant_keys=frozenset(participant_keys),
            manifest_hash=manifest_hash,
        )
        peers = participant_keys - {local_key}
        deadline = self._deadline()
        await self._broadcast_manifest(manifest, peers)
        transfer = await self._create_transfer_manager(
            local_key, manifest, manifest_hash
        )
        ready_keys = {local_key}
        rejoining: set[PublicKey] = set()

        def note_control(envelope: Envelope) -> None:
            if (
                envelope.message_type is MessageType.JOIN_REQUEST
                and envelope.sender_public_key in peers
            ):
                rejoining.add(envelope.sender_public_key)
            elif envelope.message_type is MessageType.READY:
                ready = decode_message(
                    envelope.payload,
                    ReadyMessage,
                    max_bytes=self._transport_limits.max_payload_bytes,
                )
                if ready.manifest_hash == manifest_hash:
                    ready_keys.add(envelope.sender_public_key)

        async def read_control() -> None:
            # Participants that have the checkpoint resend READY until they
            # hear START. Unread, they fill the control queue while later
            # checkpoints go out, and a full queue stops the receiver, so the
            # checkpoint's own acknowledgments could no longer arrive.
            while True:
                try:
                    envelope = await self._receiver.receive(
                        MessageChannel.CONTROL, timeout_seconds=1.0
                    )
                except TimeoutError:
                    continue
                note_control(envelope)

        reader = asyncio.create_task(read_control())
        try:
            for peer in sorted(peers):
                if reader.done():
                    await reader  # a malformed control message fails formation
                await self._send_checkpoint(
                    transfer,
                    peer,
                    manifest=manifest,
                    checkpoint_path=checkpoint_path,
                    tensor_schema=tensor_schema,
                    deadline=deadline,
                )
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if not reader.cancelled() and reader.exception() is not None:
            await reader
        validate_ready(
            manifest=manifest,
            local_public_key=local_key,
            environment=self._environment,
            dataset=self._dataset,
            checkpoint_hash=checkpoint_hash,
            local_tensor_schema=self._local_tensor_schema,
        )
        deadline = self._deadline()
        while len(ready_keys) < len(manifest.participants):
            for peer in sorted(rejoining):
                await self._send_join_accepted(peer, invitation.draft_hash)
                await self._send_manifest(manifest, peer)
            rejoining.clear()
            envelope = await self._poll_control(deadline)
            if envelope is None:
                continue  # participants resend READY until they hear START
            note_control(envelope)
        for peer in sorted(peers):
            await self._send_start(peer, manifest_hash)
        started_keys = {local_key}
        deadline = self._deadline()
        while len(started_keys) < len(manifest.participants):
            envelope = await self._poll_control(deadline)
            if envelope is None:
                for peer in sorted(peers - started_keys):
                    await self._send_start(peer, manifest_hash)
                continue
            if (
                envelope.message_type is MessageType.READY
                and envelope.sender_public_key in peers - started_keys
            ):
                await self._send_start(envelope.sender_public_key, manifest_hash)
                continue
            if envelope.message_type is not MessageType.START_ACK:
                continue
            start = decode_message(
                envelope.payload,
                StartMessage,
                max_bytes=self._transport_limits.max_payload_bytes,
            )
            if start.manifest_hash != manifest_hash:
                continue
            started_keys.add(envelope.sender_public_key)
        result = FormationResult(
            manifest=manifest,
            manifest_hash=manifest_hash,
            checkpoint_path=checkpoint_path,
        )
        append_record(
            self._event_sink,
            FormationCompletedRecord(
                run_id=manifest.run_id, node_id=local_key, manifest_hash=manifest_hash
            ),
        )
        self._formation_complete = True
        return result

    async def join(
        self,
        *,
        invitation: Invitation,
        join_timeout_seconds: float | None = None,
    ) -> FormationResult:
        """Join the initiator's group; ``join_timeout_seconds`` extends the wait
        for the rest of the group to join."""
        if (
            invitation.enrollment_expires_at is not None
            and invitation.enrollment_expires_at <= datetime.now(UTC)
        ):
            raise FormationError("invitation has expired")
        if invitation.expected_participant_count != self._draft.num_nodes:
            raise FormationError("invitation participant count does not match plan")
        local_key = await self._transport.local_public_key()
        append_record(
            self._event_sink,
            FormationStartedRecord(
                run_id=self._draft.run_id, node_id=local_key, role="participant"
            ),
        )
        initiator = invitation.initiator_public_key

        async def request_to_join() -> None:
            await self._send_control(
                destination=initiator,
                message_type=MessageType.JOIN_REQUEST,
                message_id=self._message_id(f"join-{local_key[:8]}"),
                payload=encode_message(JoinRequest(draft_hash=invitation.draft_hash)),
            )

        await request_to_join()
        accepted = False
        manifest: SealedManifest | None = None
        manifest_hash: Sha256 | None = None
        enrollment_timeout = self._enrollment_timeout_seconds(join_timeout_seconds)
        deadline = time.monotonic() + enrollment_timeout
        while manifest is None:
            envelope = await self._poll_control(deadline)
            if envelope is None:
                if not accepted:
                    await request_to_join()  # the request or its answer was lost
                continue
            if envelope.message_type is MessageType.JOIN_ACCEPTED:
                join = decode_message(
                    envelope.payload,
                    JoinAccepted,
                    max_bytes=self._transport_limits.max_payload_bytes,
                )
                if join.draft_hash == invitation.draft_hash and not accepted:
                    accepted = True
                    # Now wait for the group to fill.
                    deadline = time.monotonic() + enrollment_timeout
                continue
            if envelope.message_type is not MessageType.MANIFEST_SEALED:
                continue
            manifest = parse_sealed_json(envelope.payload)
            try:
                validate_sealed_draft(
                    manifest, expected_draft_hash=canonical_hash(self._draft)
                )
            except ValueError as error:
                raise FormationError(str(error)) from error
            manifest_hash = canonical_hash(manifest)
        if local_key not in {
            participant.public_key for participant in manifest.participants
        }:
            raise FormationError("local node was not sealed into the manifest")
        assert manifest_hash is not None
        self._receiver.configure_sealed_run(
            participant_keys=frozenset(
                participant.public_key for participant in manifest.participants
            ),
            manifest_hash=manifest_hash,
        )
        transfer = await self._create_transfer_manager(
            local_key, manifest, manifest_hash
        )
        try:
            checkpoint = await transfer.next_artifact(
                timeout_seconds=self._formation_timeout_seconds
            )
        except TimeoutError as error:
            raise FormationError("timed out waiting for initial checkpoint") from error
        validate_ready(
            manifest=manifest,
            local_public_key=local_key,
            environment=self._environment,
            dataset=self._dataset,
            checkpoint_hash=checkpoint.sha256,
            local_tensor_schema=self._local_tensor_schema,
        )
        sealed_hash = manifest_hash

        async def report_ready() -> None:
            await self._send_control(
                destination=initiator,
                message_type=MessageType.READY,
                message_id=self._message_id(f"ready-{local_key[:8]}"),
                payload=encode_message(ReadyMessage(manifest_hash=sealed_hash)),
                manifest_hash=sealed_hash,
            )

        await report_ready()
        deadline = self._deadline()
        while True:
            envelope = await self._poll_control(deadline)
            if envelope is None:
                await report_ready()  # READY or the START answering it was lost
                continue
            if (
                envelope.message_type is not MessageType.START
                or envelope.sender_public_key != initiator
            ):
                continue
            start = decode_message(
                envelope.payload,
                StartMessage,
                max_bytes=self._transport_limits.max_payload_bytes,
            )
            if start.manifest_hash != manifest_hash:
                continue
            break
        self._started = (local_key, initiator, manifest_hash)
        await self._send_start_ack()
        transfer.claim_receipt(checkpoint)
        result = FormationResult(
            manifest=manifest,
            manifest_hash=manifest_hash,
            checkpoint_path=checkpoint.path,
        )
        append_record(
            self._event_sink,
            FormationCompletedRecord(
                run_id=manifest.run_id, node_id=local_key, manifest_hash=manifest_hash
            ),
        )
        self._formation_complete = True
        return result

    async def resume(
        self,
        *,
        manifest: SealedManifest,
        checkpoint_path: Path,
        incarnation: Incarnation,
        report: ResumeMessage,
        timeout_seconds: float,
    ) -> tuple[FormationResult, dict[PublicKey, ResumeMessage]]:
        """Rejoin a sealed group after a restart; return every member's report.

        Sends RESUME to each member until that member's RESUME arrives, and
        answers each RESUME that asks for a reply. Fails after
        ``timeout_seconds`` naming the members that never answered.
        """
        local_key = await self._transport.local_public_key()
        members = {participant.public_key for participant in manifest.participants}
        if local_key not in members:
            raise FormationError("local node is not a member of the stored run")
        manifest_hash = canonical_hash(manifest)
        append_record(
            self._event_sink,
            ResumeStartedRecord(
                run_id=manifest.run_id,
                node_id=local_key,
                manifest_hash=manifest_hash,
                incarnation=incarnation,
            ),
        )
        # Round messages from members that resume first may arrive meanwhile.
        self._receiver.set_current_round(report.confirmed_round + 1)
        self._receiver.configure_sealed_run(
            participant_keys=frozenset(members), manifest_hash=manifest_hash
        )
        await self._create_transfer_manager(
            local_key, manifest, manifest_hash, incarnation=incarnation
        )
        self._resume_report = report
        peers = members - {local_key}
        reports: dict[PublicKey, ResumeMessage] = {}
        deadline = time.monotonic() + timeout_seconds
        while True:
            missing = peers - reports.keys()
            if not missing:
                break
            await self._send_resume(missing, wants_reply=True)
            await self._collect_resume_reports(reports, peers, until=deadline)
            if time.monotonic() >= deadline and peers - reports.keys():
                absent = ", ".join(sorted(key[:8] for key in peers - reports.keys()))
                self._fail_formation(
                    f"resume: {len(peers - reports.keys())} of {len(peers)} other "
                    f"member(s) did not restart within {timeout_seconds:g} s: {absent}"
                )
        append_record(
            self._event_sink,
            FormationCompletedRecord(
                run_id=manifest.run_id, node_id=local_key, manifest_hash=manifest_hash
            ),
        )
        self._formation_complete = True
        result = FormationResult(
            manifest=manifest,
            manifest_hash=manifest_hash,
            checkpoint_path=checkpoint_path,
        )
        return result, reports

    async def _collect_resume_reports(
        self,
        reports: dict[PublicKey, ResumeMessage],
        peers: set[PublicKey],
        *,
        until: float,
    ) -> None:
        """Record RESUME reports until all arrived, a resend is due or time is up."""
        interval_end = min(
            until, time.monotonic() + self._transport_limits.retry_timeout_seconds
        )
        while (
            peers - reports.keys()
            and (remaining := interval_end - time.monotonic()) > 0
        ):
            try:
                envelope = await self._receiver.receive(
                    MessageChannel.CONTROL, timeout_seconds=remaining
                )
            except TimeoutError:
                return
            # Anything else, such as RUN_FAILED from the stopped run, is stale.
            if envelope.message_type is MessageType.RESUME:
                reports[envelope.sender_public_key] = await self._answer_resume(
                    envelope
                )

    async def _answer_resume(self, envelope: Envelope) -> ResumeMessage:
        message = decode_message(
            envelope.payload,
            ResumeMessage,
            max_bytes=self._transport_limits.max_payload_bytes,
        )
        if message.wants_reply:
            await self._send_resume({envelope.sender_public_key}, wants_reply=False)
        return message

    async def _send_resume(self, peers: set[PublicKey], *, wants_reply: bool) -> None:
        """Best effort: a member whose bridge is not up yet is asked again later."""
        sender = self._sealed_sender
        report = self._resume_report
        assert sender is not None and report is not None
        payload = encode_message(report.model_copy(update={"wants_reply": wants_reply}))
        prefix = f"resume-{sender.local_public_key[:8]}"
        await asyncio.gather(
            *(
                sender.send(
                    peer,
                    message_type=MessageType.RESUME,
                    message_id=self._message_id(prefix),
                    payload=payload,
                    priority=Priority.CONTROL,
                )
                for peer in sorted(peers)
            ),
            return_exceptions=True,
        )

    async def answer_late_control(self, envelope: Envelope) -> None:
        """Answer a formation message that arrives after formation completed.

        The initiator resends START until every participant acknowledges it. A
        participant whose acknowledgement was lost has already started training,
        so the runtime hands such a START back here to acknowledge it again. A
        member that resumes later than this node gets its RESUME answered.
        """
        if (
            self._resume_report is not None
            and envelope.message_type is MessageType.RESUME
        ):
            await self._answer_resume(envelope)
            return
        if (
            self._started is None
            or envelope.message_type is not MessageType.START
            or envelope.sender_public_key != self._started[1]
        ):
            return
        start = decode_message(
            envelope.payload,
            StartMessage,
            max_bytes=self._transport_limits.max_payload_bytes,
        )
        if start.manifest_hash == self._started[2]:
            await self._send_start_ack()

    async def _broadcast_manifest(
        self, manifest: SealedManifest, peers: set[PublicKey]
    ) -> None:
        for peer in sorted(peers):
            await self._send_manifest(manifest, peer)

    async def _send_manifest(self, manifest: SealedManifest, peer: PublicKey) -> None:
        await self._send_control(
            destination=peer,
            message_type=MessageType.MANIFEST_SEALED,
            message_id=self._message_id(f"manifest-{peer[:8]}"),
            payload=canonical_json(manifest),
            manifest_hash=canonical_hash(manifest),
        )

    async def _send_checkpoint(
        self,
        transfer: TransferManager,
        peer: PublicKey,
        *,
        manifest: SealedManifest,
        checkpoint_path: Path,
        tensor_schema: TensorSchema,
        deadline: float,
    ) -> None:
        """Deliver the initial checkpoint, resending the manifest if it fails.

        A participant can receive the checkpoint only once it has the sealed
        manifest, so a failed transfer usually means the manifest was lost.
        """
        while True:
            try:
                await transfer.send_artifact(
                    destination=peer,
                    artifact_name="initial-checkpoint",
                    artifact_path=checkpoint_path,
                    codec_id=self._draft.codec_id,
                    tensor_schema=tensor_schema,
                )
                return
            except TransferError as error:
                if time.monotonic() >= deadline:
                    self._fail_formation(
                        f"could not deliver the initial checkpoint to {peer[:8]}: "
                        f"{error}",
                        error,
                    )
            await self._send_manifest(manifest, peer)

    async def _send_join_accepted(self, peer: PublicKey, draft_hash: Sha256) -> None:
        await self._send_control(
            destination=peer,
            message_type=MessageType.JOIN_ACCEPTED,
            message_id=self._message_id(f"join-accepted-{peer[:8]}"),
            payload=encode_message(JoinAccepted(draft_hash=draft_hash)),
        )

    async def _send_start(self, peer: PublicKey, manifest_hash: Sha256) -> None:
        await self._send_control(
            destination=peer,
            message_type=MessageType.START,
            message_id=self._message_id(f"start-{peer[:8]}"),
            payload=encode_message(StartMessage(manifest_hash=manifest_hash)),
            manifest_hash=manifest_hash,
        )

    async def _send_start_ack(self) -> None:
        assert self._started is not None
        local_key, initiator, manifest_hash = self._started
        await self._send_control(
            destination=initiator,
            message_type=MessageType.START_ACK,
            message_id=self._message_id(f"start-ack-{local_key[:8]}"),
            payload=encode_message(StartMessage(manifest_hash=manifest_hash)),
            manifest_hash=manifest_hash,
        )

    def _message_id(self, prefix: str) -> MessageId:
        """A fresh id: a resent message must not be dropped as a replay.

        Receivers drop repeated ids from any sender, so every prefix names the
        sending or receiving node's key.
        """
        return f"{prefix}-{next(self._message_numbers)}"

    def _deadline(self) -> float:
        return time.monotonic() + self._formation_timeout_seconds

    async def _poll_control(self, deadline: float) -> Envelope | None:
        """The next control message, or None after a resend interval without one.

        AXL delivery is best-effort, so each formation step resends its message
        at this interval until the reply it waits for arrives.
        """
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            self._fail_formation("formation control deadline exceeded")
        try:
            return await self._receiver.receive(
                MessageChannel.CONTROL,
                timeout_seconds=min(
                    remaining, self._transport_limits.retry_timeout_seconds
                ),
            )
        except TimeoutError:
            return None

    async def _create_transfer_manager(
        self,
        local_public_key: PublicKey,
        manifest: SealedManifest,
        manifest_hash: Sha256,
        *,
        incarnation: Incarnation = 0,
    ) -> TransferManager:
        sender = EnvelopeSender(
            scheduler=self._scheduler,
            local_public_key=local_public_key,
            run_id=manifest.run_id,
            manifest_hash=manifest_hash,
            algorithm_id=manifest.algorithm_id,
            transport_limits=manifest.transport,
            incarnation=incarnation,
        )
        manager = TransferManager(
            sender=sender,
            receiver=self._receiver,
            artifact_root=self._artifact_root,
            max_inflight_bytes=manifest.transport.artifact_store_capacity_limit,
            event_sink=self._event_sink,
        )
        await manager.start()
        self._transfer_manager = manager
        self._sealed_sender = sender
        return manager

    async def _next_control(self, timeout_seconds: float | None = None) -> Envelope:
        try:
            return await self._receiver.receive(
                MessageChannel.CONTROL,
                timeout_seconds=self._formation_timeout_seconds
                if timeout_seconds is None
                else timeout_seconds,
            )
        except TimeoutError as error:
            self._fail_formation("formation control deadline exceeded", error)

    def _enrollment_timeout_seconds(self, join_timeout_seconds: float | None) -> float:
        return max(self._formation_timeout_seconds, join_timeout_seconds or 0.0)

    async def _next_join(
        self,
        enrollment_expires_at: datetime | None,
        *,
        joined: int,
        timeout_seconds: float,
    ) -> Envelope:
        """Next control message while enrolling; fail once enrollment has closed."""
        if enrollment_expires_at is None:
            return await self._next_control(timeout_seconds)
        remaining = (enrollment_expires_at - datetime.now(UTC)).total_seconds()
        closed = (
            f"joining closed at {enrollment_expires_at.isoformat()} with "
            f"{joined} of {self._draft.num_nodes} participants joined"
        )
        if remaining <= 0:
            self._fail_formation(closed)
        if remaining >= timeout_seconds:
            return await self._next_control(timeout_seconds)
        try:
            return await self._receiver.receive(
                MessageChannel.CONTROL, timeout_seconds=remaining
            )
        except TimeoutError as error:
            self._fail_formation(closed, error)

    def _fail_formation(
        self, message: str, cause: BaseException | None = None
    ) -> NoReturn:
        append_record(
            self._event_sink,
            FormationFailedRecord(run_id=self._draft.run_id, error=message),
        )
        raise FormationError(message) from cause

    @property
    def _formation_timeout_seconds(self) -> float:
        retry_budget = self._transport_limits.retry_timeout_seconds * (
            self._transport_limits.max_retries + 4
        )
        transfer_budget = (
            self._transport_limits.transfer_lifetime_limit
            * self._draft.num_nodes
        )
        return max(retry_budget, transfer_budget)

    async def _send_control(
        self,
        *,
        destination: PublicKey,
        message_type: MessageType,
        message_id: MessageId,
        payload: bytes,
        manifest_hash: Sha256 | None = None,
    ) -> None:
        sender = EnvelopeSender(
            scheduler=self._scheduler,
            local_public_key=await self._transport.local_public_key(),
            run_id=self._draft.run_id,
            manifest_hash=manifest_hash or UNSEALED_MANIFEST_HASH,
            algorithm_id=self._draft.algorithm_id,
            transport_limits=self._transport_limits,
        )
        await sender.send(
            destination,
            message_type=message_type,
            message_id=message_id,
            payload=payload,
            priority=Priority.CONTROL,
        )
