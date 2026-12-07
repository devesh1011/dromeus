"""Inbound message routing."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeVar

from dromeus.errors import RunError
from dromeus.manifests.models import (
    AlgorithmId,
    MessageId,
    PublicKey,
    RoundId,
    RunId,
    Sha256,
)
from dromeus.protocol.codec import EnvelopeError, decode_envelope
from dromeus.protocol.models import Envelope, Incarnation, MessageType
from dromeus.telemetry.events import EventSink, emit_event
from dromeus.transport.interface import AsyncTransport, TransportError

CONTROL_TYPES = {
    MessageType.JOIN_REQUEST,
    MessageType.JOIN_ACCEPTED,
    MessageType.MANIFEST_SEALED,
    MessageType.READY,
    MessageType.START,
    MessageType.START_ACK,
    MessageType.RUN_FAILED,
    MessageType.RUN_COMPLETE,
    MessageType.RESUME,
}
TRANSFER_TYPES = {
    MessageType.TRANSFER_BEGIN,
    MessageType.CHUNK,
}
ACK_TYPES = {MessageType.CHUNK_ACK}
TELEMETRY_TYPES = {MessageType.CONSENSUS_SKETCH}
ROUND_TRACKED_TYPES = TRANSFER_TYPES | {
    MessageType.UPDATE_READY,
    MessageType.ROUND_COMMITTED,
    MessageType.CONSENSUS_SKETCH,
}
IDEMPOTENT_TYPES = {MessageType.UPDATE_READY, MessageType.ROUND_COMMITTED}
MAX_FUTURE_ROUND_MESSAGES = 64
MAX_TELEMETRY_ROUND_AGE = 64


class ReceiverError(RunError):
    """Inbound traffic violated routing policy."""


class MessageChannel(StrEnum):
    CONTROL = "control"
    TRANSFER = "transfer"
    ACKNOWLEDGMENT = "acknowledgment"
    TELEMETRY = "telemetry"
    PAIR_COMMIT = "pair_commit"


@dataclass
class ReceiverPolicy:
    run_id: RunId | None = None
    manifest_hash: Sha256 | None = None
    algorithm_id: AlgorithmId | None = None
    participant_keys: frozenset[PublicKey] | None = None
    current_round: Callable[[], int] = lambda: 0
    max_payload_bytes: int = 8 * 1024 * 1024


@dataclass
class ReceiverStats:
    """Valid/rejected traffic and valid telemetry discarded on saturation."""

    accepted_messages: int = 0
    rejected_messages: int = 0
    dropped_telemetry_messages: int = 0


@dataclass
class Receiver:
    transport: AsyncTransport
    _policy: ReceiverPolicy = field(default_factory=ReceiverPolicy)
    stats: ReceiverStats = field(default_factory=ReceiverStats)
    event_sink: EventSink | None = None

    def __post_init__(self) -> None:
        self._queues = {
            channel: asyncio.Queue[Envelope](maxsize=64) for channel in MessageChannel
        }
        # Values are the message round for round-tracked types, else None.
        # Round-tracked entries are pruned once the round window rejects them.
        # Keys carry the sender incarnation: a restarted node reuses message ids.
        self._seen_messages: dict[tuple[Incarnation, MessageId], RoundId | None] = {}
        self._seen_idempotent_messages: dict[
            tuple[PublicKey, Incarnation, MessageId], RoundId | None
        ] = {}
        # The newest incarnation seen from each sender. A node restarts only
        # after its previous process stopped, so older incarnations are stale.
        self._incarnations: dict[PublicKey, Incarnation] = {}
        # When this node last accepted a message from each sender: a peer that
        # sends anything, heartbeats included, is still running.
        self._last_heard: dict[PublicKey, float] = {}
        self._future_round_messages: list[Envelope] = []
        self._future_round_transfer_by_sender: dict[PublicKey, MessageId] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    def last_heard(self, peer: PublicKey) -> float | None:
        """`time.monotonic()` of the last message accepted from `peer`."""
        return self._last_heard.get(peer)

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="dromeus-recv")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task

    async def _run(self) -> None:
        while not self._stop.is_set():
            try:
                inbound = await self.transport.recv(timeout_seconds=0.1)
            except TransportError as error:
                emit_event(
                    "transport_receive_failed",
                    run_id=self._policy.run_id,
                    error=str(error),
                    sink=self.event_sink,
                )
                continue
            if inbound is None:
                continue
            try:
                envelope = decode_envelope(
                    inbound.payload,
                    authenticated_sender=inbound.sender_public_key,
                    participant_keys=self._policy.participant_keys,
                    max_payload_bytes=self._policy.max_payload_bytes,
                )
                should_route = self._validate_envelope(envelope)
            except (EnvelopeError, ReceiverError, TransportError) as error:
                self._reject(inbound.sender_public_key, str(error))
                continue
            if should_route:
                should_route = await self._route(envelope)
            self.stats.accepted_messages += 1
            if envelope.message_type is MessageType.HEARTBEAT:
                continue  # only liveness; not worth an event every few seconds
            emit_event(
                "message_received",
                run_id=envelope.run_id,
                message_id=envelope.message_id,
                transfer_id=envelope.correlation_id,
                peer_id=envelope.sender_public_key,
                round_id=envelope.round_id,
                message_type=envelope.message_type,
                routed=should_route,
                sink=self.event_sink,
            )

    def _reject(self, sender: PublicKey, error: str) -> None:
        self.stats.rejected_messages += 1
        emit_event(
            "message_rejected",
            run_id=self._policy.run_id,
            peer_id=sender,
            error=error,
            sink=self.event_sink,
        )

    def _is_superseded(self, envelope: Envelope) -> bool:
        latest = self._incarnations.get(envelope.sender_public_key, 0)
        return envelope.sender_incarnation < latest

    def _observe_incarnation(self, envelope: Envelope) -> None:
        sender = envelope.sender_public_key
        if self._is_superseded(envelope):
            raise ReceiverError("message from an earlier incarnation")
        if envelope.sender_incarnation == self._incarnations.get(sender, 0):
            return
        self._incarnations[sender] = envelope.sender_incarnation
        self._future_round_messages = [
            buffered
            for buffered in self._future_round_messages
            if not self._is_superseded(buffered)
        ]
        self._index_future_transfers()

    def _validate_envelope(self, envelope: Envelope) -> bool:
        if self._policy.run_id is not None and envelope.run_id != self._policy.run_id:
            raise ReceiverError("unexpected run id")
        if (
            self._policy.manifest_hash is not None
            and envelope.manifest_hash != self._policy.manifest_hash
        ):
            raise ReceiverError("unexpected manifest hash")
        if (
            self._policy.algorithm_id is not None
            and envelope.algorithm_id != self._policy.algorithm_id
        ):
            raise ReceiverError("unexpected algorithm id")
        self._observe_incarnation(envelope)
        self._last_heard[envelope.sender_public_key] = time.monotonic()
        if envelope.message_type is MessageType.HEARTBEAT:
            return False  # liveness only: never routed, never replay-tracked
        tracked_round = (
            envelope.round_id
            if envelope.message_type in ROUND_TRACKED_TYPES
            else None
        )
        idempotent_key: tuple[PublicKey, Incarnation, MessageId] | None = None
        if envelope.message_type in IDEMPOTENT_TYPES:
            idempotent_key = (
                envelope.sender_public_key,
                envelope.sender_incarnation,
                envelope.message_id,
            )
            if idempotent_key in self._seen_idempotent_messages:
                return False
        elif envelope.message_type not in TRANSFER_TYPES | ACK_TYPES:
            seen_key = (envelope.sender_incarnation, envelope.message_id)
            if seen_key in self._seen_messages:
                raise ReceiverError("replayed message id")
            self._seen_messages[seen_key] = tracked_round
        if (
            envelope.message_type in ROUND_TRACKED_TYPES
            and envelope.round_id is not None
        ):
            should_route = self._validate_round_window(envelope)
            if idempotent_key is not None:
                self._seen_idempotent_messages[idempotent_key] = tracked_round
            return should_route
        if idempotent_key is not None:
            self._seen_idempotent_messages[idempotent_key] = tracked_round
        return True

    def _validate_round_window(self, envelope: Envelope) -> bool:
        current_round = self._policy.current_round()
        assert envelope.round_id is not None
        if envelope.message_type is MessageType.CONSENSUS_SKETCH:
            if envelope.round_id <= current_round:
                if current_round - envelope.round_id > MAX_TELEMETRY_ROUND_AGE:
                    raise ReceiverError("stale telemetry message")
                return True
        if envelope.round_id < current_round:
            raise ReceiverError("stale message")
        if envelope.round_id > current_round + 1:
            raise ReceiverError("message too far in future")
        if envelope.round_id == current_round + 1:
            if any(
                buffered.sender_public_key == envelope.sender_public_key
                and buffered.sender_incarnation == envelope.sender_incarnation
                and buffered.message_id == envelope.message_id
                for buffered in self._future_round_messages
            ):
                return False
            if len(self._future_round_messages) >= MAX_FUTURE_ROUND_MESSAGES:
                raise ReceiverError("future-round message buffer is full")
            if envelope.message_type in TRANSFER_TYPES:
                transfer_id = envelope.correlation_id
                if transfer_id is None:
                    raise ReceiverError("future-round transfer has no correlation id")
                existing_transfer = self._future_round_transfer_by_sender.get(
                    envelope.sender_public_key
                )
                if existing_transfer is not None and existing_transfer != transfer_id:
                    raise ReceiverError("too many future-round updates from sender")
                self._future_round_transfer_by_sender[envelope.sender_public_key] = (
                    transfer_id
                )
            self._future_round_messages.append(envelope)
            return False
        return True

    async def _route(self, envelope: Envelope) -> bool:
        if envelope.message_type in CONTROL_TYPES:
            return await self._enqueue_required(MessageChannel.CONTROL, envelope)
        if envelope.message_type in TRANSFER_TYPES:
            return await self._enqueue_required(MessageChannel.TRANSFER, envelope)
        if envelope.message_type in ACK_TYPES:
            return await self._enqueue_required(MessageChannel.ACKNOWLEDGMENT, envelope)
        if envelope.message_type in TELEMETRY_TYPES:
            # Drop incoming telemetry rather than stopping the sole transport reader.
            try:
                self._queues[MessageChannel.TELEMETRY].put_nowait(envelope)
            except asyncio.QueueFull:
                self.stats.dropped_telemetry_messages += 1
                emit_event(
                    "telemetry_message_dropped",
                    run_id=envelope.run_id,
                    message_id=envelope.message_id,
                    peer_id=envelope.sender_public_key,
                    round_id=envelope.round_id,
                    reason="queue_full",
                    dropped_telemetry_messages=self.stats.dropped_telemetry_messages,
                    sink=self.event_sink,
                )
                return False
            return True
        return await self._enqueue_required(MessageChannel.PAIR_COMMIT, envelope)

    async def _enqueue_required(
        self, channel: MessageChannel, envelope: Envelope
    ) -> bool:
        """Keep protocol backpressure, allowing shutdown to end a blocked put."""
        queue = self._queues[channel]
        try:
            queue.put_nowait(envelope)
            return True
        except asyncio.QueueFull:
            pass
        admission = asyncio.create_task(queue.put(envelope))
        stopping = asyncio.create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait(
                (admission, stopping), return_when=asyncio.FIRST_COMPLETED
            )
            if admission in done:
                admission.result()
                return True
            return False
        finally:
            for task in (admission, stopping):
                if not task.done():
                    task.cancel()
            await asyncio.gather(admission, stopping, return_exceptions=True)

    async def receive(
        self,
        channel: MessageChannel,
        *,
        timeout_seconds: float | None = None,
    ) -> Envelope:
        """Return the next validated message for a protocol channel.

        Messages queued before their sender restarted are dropped here.
        """
        queue = self._queues[channel]
        async with asyncio.timeout(timeout_seconds):
            while True:
                envelope = await queue.get()
                if not self._is_superseded(envelope):
                    return envelope
                self._reject(
                    envelope.sender_public_key, "message from an earlier incarnation"
                )

    def configure_sealed_run(
        self,
        *,
        manifest_hash: Sha256,
        participant_keys: frozenset[PublicKey],
    ) -> None:
        self._policy.manifest_hash = manifest_hash
        self._policy.participant_keys = participant_keys

    def set_current_round(self, round_id: RoundId) -> None:
        """Advance round validation after a pair commit is durable."""
        self._policy.current_round = lambda: round_id
        # Every round-tracked type is rejected once older than the telemetry age.
        oldest_routable = round_id - MAX_TELEMETRY_ROUND_AGE
        _forget_rounds_before(self._seen_messages, oldest_routable)
        _forget_rounds_before(self._seen_idempotent_messages, oldest_routable)

    async def advance_round(self, next_round: RoundId) -> None:
        ready = [
            envelope
            for envelope in self._future_round_messages
            if envelope.round_id == next_round
        ]
        self._future_round_messages = [
            envelope
            for envelope in self._future_round_messages
            if envelope.round_id != next_round
        ]
        self._index_future_transfers()
        for envelope in ready:
            await self._route(envelope)

    def _index_future_transfers(self) -> None:
        self._future_round_transfer_by_sender = {
            envelope.sender_public_key: envelope.correlation_id
            for envelope in self._future_round_messages
            if envelope.message_type in TRANSFER_TYPES
            and envelope.correlation_id is not None
        }


_K = TypeVar("_K")


def _forget_rounds_before(seen: dict[_K, RoundId | None], round_id: int) -> None:
    expired = [
        key
        for key, seen_round in seen.items()
        if seen_round is not None and seen_round < round_id
    ]
    for key in expired:
        del seen[key]
