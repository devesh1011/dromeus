"""The metrics record a node may export to a collector.

A node already writes everything a dashboard needs to its JSONL event log.
`export_record` picks the events worth sharing and turns each into a small,
versioned record: readiness, each committed round, the group's consensus spread
and this node's distance from it, divergence warnings, and completion or
failure. Every other event returns None.

An exported record carries no weights, no data, no full keys and no error
messages: nodes appear by the first 8 characters of their public key (as in
`dromeus watch`), and a failure by its error type only, because messages can
name local paths. Evaluation metrics are exported under the names the
application chose.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Literal, TypeAlias, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

from dromeus.telemetry.evidence import (
    ConsensusObservationEvidence,
    DivergenceStatusEvidence,
    EvidenceError,
    NodeConsensusDistanceEvidence,
    RoundMetricsEvidence,
    RunFailedEvidence,
    decode_evidence,
)

EXPORT_VERSION = 1
SHORT_KEY_LENGTH = 8

ShortKey = Annotated[
    str, StringConstraints(min_length=1, max_length=SHORT_KEY_LENGTH, pattern=r"^\S+$")
]
DivergenceState = Literal[
    "warming_up", "healthy", "suspect", "diverging", "insufficient_data"
]


class _ExportBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    export_version: Literal[1] = EXPORT_VERSION
    timestamp: datetime
    run_id: str = Field(min_length=1, max_length=256)
    node: ShortKey

    @field_validator("timestamp")
    @classmethod
    def timestamp_has_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("export timestamp must include a timezone")
        return value


class NodeReadyExport(_ExportBase):
    """The group formed and this node is about to train."""

    kind: Literal["node_ready"] = "node_ready"
    manifest_hash: str = Field(min_length=64, max_length=64)


class RoundExport(_ExportBase):
    """One round this node committed."""

    kind: Literal["round"] = "round"
    round: int = Field(ge=0)
    peer: ShortKey | None = None  # None: the node sat out the round
    local_loss: float | None = None
    evaluation_metrics: dict[str, float] = Field(default_factory=dict)
    round_seconds: float = Field(ge=0)
    bytes_sent: int | None = Field(default=None, gt=0)
    retries: int = Field(ge=0)


class ConsensusExport(_ExportBase):
    """The group's normalized RMS spread for one round, as this node measured it."""

    kind: Literal["consensus"] = "consensus"
    round: int = Field(ge=0)
    group_spread: float = Field(ge=0)


class NodeDistanceExport(_ExportBase):
    """This node's normalized distance from the group mean for one round."""

    kind: Literal["node_distance"] = "node_distance"
    round: int = Field(ge=0)
    distance: float = Field(ge=0)


class DivergenceExport(_ExportBase):
    """The divergence detector changed state."""

    kind: Literal["divergence"] = "divergence"
    round: int = Field(ge=0)
    state: DivergenceState
    warning: bool
    reason: str = Field(min_length=1, max_length=64)


class NodeCompleteExport(_ExportBase):
    """This node finished the run."""

    kind: Literal["node_complete"] = "node_complete"
    committed_rounds: int = Field(ge=0)


class NodeFailedExport(_ExportBase):
    """This node's run failed. The message stays in the local log."""

    kind: Literal["node_failed"] = "node_failed"
    error_type: str = Field(min_length=1, max_length=128)


ExportRecord: TypeAlias = (
    NodeReadyExport
    | RoundExport
    | ConsensusExport
    | NodeDistanceExport
    | DivergenceExport
    | NodeCompleteExport
    | NodeFailedExport
)

_EVIDENCE_EVENTS = frozenset(
    {
        "round_metrics",
        "consensus_observation",
        "node_consensus_distance",
        "divergence_status",
        "run_failed",
    }
)


def export_record(record: Mapping[str, object]) -> ExportRecord | None:
    """Map one event-log record to an export record, or None if it is not one.

    Malformed records also return None: export is best-effort and must never
    affect the node writing the log.
    """
    event = record.get("event")
    try:
        if event in _EVIDENCE_EVENTS:
            return _from_evidence(record)
        if event == "node_ready":
            return NodeReadyExport(
                timestamp=_timestamp(record),
                run_id=_str(record, "run_id"),
                node=_short(_str(record, "node_id")),
                manifest_hash=_str(record, "manifest_hash"),
            )
        if event == "node_complete":
            committed = record.get("committed_rounds")
            if isinstance(committed, bool) or not isinstance(committed, int):
                return None
            return NodeCompleteExport(
                timestamp=_timestamp(record),
                run_id=_str(record, "run_id"),
                node=_short(_str(record, "node_id")),
                committed_rounds=committed,
            )
    except (_Malformed, ValidationError, EvidenceError):
        return None
    return None


def export_json(record: ExportRecord) -> dict[str, object]:
    """One export record as a JSON-compatible mapping."""
    return cast(dict[str, object], record.model_dump(mode="json"))


def _from_evidence(record: Mapping[str, object]) -> ExportRecord | None:
    try:
        text = json.dumps(dict(record), allow_nan=False)
    except (TypeError, ValueError):
        return None
    evidence = decode_evidence(text)
    timestamp, run_id, node = (
        evidence.timestamp,
        evidence.run_id,
        _short(evidence.node_id),
    )
    if isinstance(evidence, RoundMetricsEvidence):
        round_seconds = math.fsum(
            (
                evidence.local_compute_seconds,
                evidence.peer_wait_seconds,
                evidence.transfer_seconds,
                evidence.mixing_seconds,
                evidence.evaluation_seconds,
            )
        )
        return RoundExport(
            timestamp=timestamp,
            run_id=run_id,
            node=node,
            round=evidence.round_id,
            peer=None if evidence.peer_id is None else _short(evidence.peer_id),
            local_loss=evidence.local_loss,
            evaluation_metrics=dict(evidence.evaluation_metrics),
            round_seconds=round_seconds,
            bytes_sent=evidence.encoded_artifact_bytes,
            retries=evidence.retries,
        )
    if isinstance(evidence, ConsensusObservationEvidence):
        return ConsensusExport(
            timestamp=timestamp,
            run_id=run_id,
            node=node,
            round=evidence.round_id,
            group_spread=evidence.normalized_rms,
        )
    if isinstance(evidence, NodeConsensusDistanceEvidence):
        return NodeDistanceExport(
            timestamp=timestamp,
            run_id=run_id,
            node=node,
            round=evidence.round_id,
            distance=evidence.normalized_distance,
        )
    if isinstance(evidence, DivergenceStatusEvidence):
        return DivergenceExport(
            timestamp=timestamp,
            run_id=run_id,
            node=node,
            round=evidence.detection_round,
            state=evidence.state,
            warning=evidence.warning_active,
            reason=evidence.reason,
        )
    if isinstance(evidence, RunFailedEvidence):
        return NodeFailedExport(
            timestamp=timestamp,
            run_id=run_id,
            node=node,
            error_type=evidence.error_type,
        )
    return None


class _Malformed(Exception):
    """A lifecycle event is missing or mistypes a field the export needs."""


def _short(public_key: str) -> str:
    return public_key[:SHORT_KEY_LENGTH]


def _str(record: Mapping[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise _Malformed(key)
    return value


def _timestamp(record: Mapping[str, object]) -> datetime:
    try:
        return datetime.fromisoformat(_str(record, "timestamp"))
    except ValueError as error:
        raise _Malformed("timestamp") from error


__all__ = [
    "EXPORT_VERSION",
    "ConsensusExport",
    "DivergenceExport",
    "ExportRecord",
    "NodeCompleteExport",
    "NodeDistanceExport",
    "NodeFailedExport",
    "NodeReadyExport",
    "RoundExport",
    "export_json",
    "export_record",
]
