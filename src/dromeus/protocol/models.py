"""Closed models carried by the Dromeus wire protocol."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from dromeus.protocol.version import PROTOCOL_VERSION

Identifier = Annotated[
    str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
]
RunId = Identifier
MessageId = Identifier
TransferId = Identifier
AlgorithmId = Identifier
RoundId = Annotated[int, Field(ge=0)]
# A node's restart count within one run: 0 for the first start, +1 per resume.
Incarnation = Annotated[int, Field(ge=0)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
PublicKey = Annotated[
    str, StringConstraints(min_length=1, max_length=512, pattern=r"^\S+$")
]

MAGIC: Final = b"DRM1"
# Upper bound on the encoded size of a chunk message beyond its data bytes.
CHUNK_FRAMING_BYTES: Final = 512


class DomainModel(BaseModel):
    """Closed, immutable value object used at protocol seams."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Tensor(DomainModel):
    name: Identifier
    dtype: Literal["float16", "float32", "float64", "int8", "int32", "int64"]
    shape: tuple[Annotated[int, Field(gt=0)], ...]


class TensorSchema(DomainModel):
    tensors: tuple[Tensor, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_names(self) -> Self:
        names = [tensor.name for tensor in self.tensors]
        if len(names) != len(set(names)):
            raise ValueError("tensor names must be unique")
        return self


class MessageType(StrEnum):
    JOIN_REQUEST = "JOIN_REQUEST"
    JOIN_ACCEPTED = "JOIN_ACCEPTED"
    MANIFEST_SEALED = "MANIFEST_SEALED"
    READY = "READY"
    START = "START"
    START_ACK = "START_ACK"
    RUN_FAILED = "RUN_FAILED"
    RUN_COMPLETE = "RUN_COMPLETE"
    TRANSFER_BEGIN = "TRANSFER_BEGIN"
    CHUNK = "CHUNK"
    CHUNK_ACK = "CHUNK_ACK"
    UPDATE_READY = "UPDATE_READY"
    ROUND_COMMITTED = "ROUND_COMMITTED"
    CONSENSUS_SKETCH = "CONSENSUS_SKETCH"
    RESUME = "RESUME"
    HEARTBEAT = "HEARTBEAT"


class Envelope(DomainModel):
    magic: Literal[b"DRM1"] = MAGIC
    protocol_version: Literal[1] = PROTOCOL_VERSION
    message_type: MessageType
    message_id: MessageId
    run_id: RunId
    manifest_hash: Sha256
    sender_public_key: PublicKey
    sender_incarnation: Incarnation
    algorithm_id: AlgorithmId
    round_id: RoundId | None = None
    correlation_id: MessageId | None = None
    payload_length: Annotated[int, Field(ge=0)]
    payload_sha256: Sha256
    payload: bytes

    @model_validator(mode="after")
    def valid_payload(self) -> Envelope:
        if len(self.payload) != self.payload_length:
            raise ValueError("payload length does not match envelope")
        if hashlib.sha256(self.payload).hexdigest() != self.payload_sha256:
            raise ValueError("payload checksum does not match envelope")
        return self


class JoinRequest(DomainModel):
    draft_hash: Sha256


class JoinAccepted(DomainModel):
    draft_hash: Sha256


class ReadyMessage(DomainModel):
    manifest_hash: Sha256


class StartMessage(DomainModel):
    manifest_hash: Sha256


class TransferBegin(DomainModel):
    transfer_id: TransferId
    artifact_name: Identifier
    total_size_bytes: int = Field(gt=0)
    total_sha256: Sha256
    chunk_count: int = Field(gt=0)
    codec_id: Identifier
    tensor_schema: TensorSchema


class Chunk(DomainModel):
    transfer_id: TransferId
    chunk_index: int = Field(ge=0)
    chunk_count: int = Field(gt=0)
    chunk_sha256: Sha256
    data: bytes


class ChunkAck(DomainModel):
    transfer_id: TransferId
    chunk_index: int = Field(ge=0)
    chunk_sha256: Sha256


class PairCommitMessage(DomainModel):
    round_id: RoundId
    checksum: Sha256


class RunFailedMessage(DomainModel):
    round_id: RoundId
    error_type: str
    reason: str


class ResumeMessage(DomainModel):
    """A restarted node's durable progress, sent to every member before resuming.

    ``confirmed_round`` is -1 when no round was confirmed. ``prepared_round`` is
    the round persisted but not yet confirmed, if any. A node still waiting for
    the group sets ``wants_reply``; the answer does not, so answers never loop.
    """

    confirmed_round: int = Field(ge=-1)
    prepared_round: RoundId | None = None
    wants_reply: bool = False

    @model_validator(mode="after")
    def prepared_follows_confirmed(self) -> Self:
        if (
            self.prepared_round is not None
            and self.prepared_round != self.confirmed_round + 1
        ):
            raise ValueError("prepared round must follow the confirmed round")
        return self


def create_envelope(
    *,
    message_type: MessageType,
    message_id: MessageId,
    run_id: RunId,
    manifest_hash: Sha256,
    sender_public_key: PublicKey,
    algorithm_id: AlgorithmId,
    payload: bytes,
    sender_incarnation: Incarnation = 0,
    round_id: RoundId | None = None,
    correlation_id: MessageId | None = None,
) -> Envelope:
    return Envelope(
        message_type=message_type,
        message_id=message_id,
        run_id=run_id,
        manifest_hash=manifest_hash,
        sender_public_key=sender_public_key,
        sender_incarnation=sender_incarnation,
        algorithm_id=algorithm_id,
        round_id=round_id,
        correlation_id=correlation_id,
        payload_length=len(payload),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        payload=payload,
    )


__all__ = [
    "CHUNK_FRAMING_BYTES",
    "AlgorithmId",
    "Chunk",
    "ChunkAck",
    "DomainModel",
    "Envelope",
    "Identifier",
    "Incarnation",
    "JoinAccepted",
    "JoinRequest",
    "MAGIC",
    "MessageId",
    "MessageType",
    "PairCommitMessage",
    "PublicKey",
    "ReadyMessage",
    "ResumeMessage",
    "RoundId",
    "RunFailedMessage",
    "RunId",
    "Sha256",
    "StartMessage",
    "Tensor",
    "TensorSchema",
    "TransferBegin",
    "TransferId",
    "create_envelope",
]
