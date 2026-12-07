"""The records a dashboard agent sends: a redacted view of one node's event log.

A node writes everything the dashboard shows to its JSONL event log. `to_record`
keeps the few events a viewer needs and drops everything else, including every
key, path and error message: a record names its node by the label the operator
gave the agent, and a failure carries no text, because messages can name local
paths. Evaluation metrics keep the names the task chose.

`check_record` is the collector's side: it accepts only records of this shape.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, cast

from dromeus.telemetry.progress import (
    ConsensusMeasured,
    NodeReady,
    NodeStarted,
    ResumeStarted,
    RoundCommitted,
    RunCompleted,
    RunFailed,
    RunResumed,
    parse_progress,
)

Record = dict[str, Any]

LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$")
_METRIC_NAME = re.compile(r"^[A-Za-z0-9_.:/-]{1,64}$")
_MAX_METRICS = 16
_STATES = {"warming_up", "healthy", "suspect", "diverging", "insufficient_data"}
KINDS = {
    "started",
    "ready",
    "resume_wait",
    "resumed",
    "round",
    "consensus",
    "divergence",
    "complete",
    "failed",
}


class RecordError(ValueError):
    """A record the collector refuses."""


def to_record(event: Mapping[str, object]) -> Record | None:
    """The dashboard record for one decoded log line, or None to skip it."""
    if event.get("event") == "divergence_status":
        return _divergence(event)
    item = parse_progress(event)
    if isinstance(item, NodeStarted):
        return {"kind": "started", "run_id": item.run_id}
    if isinstance(item, NodeReady):
        return {"kind": "ready", "run_id": item.run_id}
    if isinstance(item, ResumeStarted):
        return {"kind": "resume_wait", "incarnation": item.incarnation}
    if isinstance(item, RunResumed):
        return {"kind": "resumed", "round": item.round_id}
    if isinstance(item, RoundCommitted):
        return {
            "kind": "round",
            "round": item.round_id,
            "sat_out": item.peer_id is None,
            "loss": item.local_loss,
            "metrics": dict(
                sorted(
                    (name, value)
                    for name, value in item.metrics.items()
                    if _METRIC_NAME.match(name) and math.isfinite(value)
                )[:_MAX_METRICS]
            ),
            "round_seconds": item.round_seconds,
            "bytes_sent": item.encoded_bytes,
        }
    if isinstance(item, ConsensusMeasured):
        return {"kind": "consensus", "round": item.round_id, "spread": item.normalized_rms}
    if isinstance(item, RunCompleted):
        return {"kind": "complete", "committed_rounds": item.committed_rounds}
    if isinstance(item, RunFailed):
        return {"kind": "failed", "round": item.round_id}
    return None


def _divergence(event: Mapping[str, object]) -> Record | None:
    detection_round, state = event.get("detection_round"), event.get("state")
    warning = event.get("warning_active")
    if (
        not isinstance(detection_round, int)
        or isinstance(detection_round, bool)
        or state not in _STATES
        or not isinstance(warning, bool)
    ):
        return None
    return {
        "kind": "divergence",
        "round": detection_round,
        "state": state,
        "warning": warning,
    }


def check_record(value: object) -> Record:
    """Validate one record an agent posted; raise RecordError if it is not one."""
    if not isinstance(value, dict):
        raise RecordError("record must be an object")
    record = cast(dict[str, object], value)
    kind = record.get("kind")
    if kind not in KINDS:
        raise RecordError(f"unknown kind {kind!r}")
    _label(record, "node")
    _label(record, "region")
    _number(record, "time", minimum=0)
    allowed = {"kind", "node", "region", "time"}
    if kind in ("started", "ready"):
        _text(record, "run_id", 256)
        allowed |= {"run_id"}
    elif kind == "resume_wait":
        _integer(record, "incarnation")
        allowed |= {"incarnation"}
    elif kind == "resumed":
        _integer(record, "round")
        allowed |= {"round"}
    elif kind == "round":
        _integer(record, "round")
        if not isinstance(record.get("sat_out"), bool):
            raise RecordError("sat_out must be a boolean")
        _number(record, "loss", optional=True)
        _number(record, "round_seconds", minimum=0)
        _integer(record, "bytes_sent", optional=True)
        _metrics(record.get("metrics"))
        allowed |= {"round", "sat_out", "loss", "metrics", "round_seconds", "bytes_sent"}
    elif kind == "consensus":
        _integer(record, "round")
        _number(record, "spread", minimum=0)
        allowed |= {"round", "spread"}
    elif kind == "divergence":
        _integer(record, "round")
        if record.get("state") not in _STATES:
            raise RecordError("unknown divergence state")
        if not isinstance(record.get("warning"), bool):
            raise RecordError("warning must be a boolean")
        allowed |= {"round", "state", "warning"}
    elif kind == "complete":
        _integer(record, "committed_rounds")
        allowed |= {"committed_rounds"}
    else:  # failed
        _integer(record, "round", optional=True)
        allowed |= {"round"}
    extra = set(record) - allowed
    if extra:
        raise RecordError(f"unexpected fields {sorted(extra)}")
    return record


def _label(record: Mapping[str, object], key: str) -> None:
    value = record.get(key)
    if not isinstance(value, str) or not LABEL.match(value):
        raise RecordError(f"{key} must be 1-40 letters, digits, spaces, '.', '_' or '-'")


def _text(record: Mapping[str, object], key: str, limit: int) -> None:
    value = record.get(key)
    if not isinstance(value, str) or not 0 < len(value) <= limit:
        raise RecordError(f"{key} must be a string of 1-{limit} characters")


def _integer(record: Mapping[str, object], key: str, *, optional: bool = False) -> None:
    value = record.get(key)
    if value is None and optional:
        return
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RecordError(f"{key} must be a non-negative integer")


def _number(
    record: Mapping[str, object],
    key: str,
    *,
    optional: bool = False,
    minimum: float | None = None,
) -> None:
    value = record.get(key)
    if value is None and optional:
        return
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or (minimum is not None and value < minimum)
    ):
        raise RecordError(f"{key} must be a finite number")


def _metrics(value: object) -> None:
    if not isinstance(value, dict):
        raise RecordError("metrics must be an object")
    metrics = cast(dict[object, object], value)
    if len(metrics) > _MAX_METRICS:
        raise RecordError(f"at most {_MAX_METRICS} metrics")
    for name, number in metrics.items():
        if not isinstance(name, str) or not _METRIC_NAME.match(name):
            raise RecordError("metric names must be 1-64 plain characters")
        if (
            not isinstance(number, int | float)
            or isinstance(number, bool)
            or not math.isfinite(number)
        ):
            raise RecordError("metric values must be finite numbers")
