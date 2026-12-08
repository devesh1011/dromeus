"""Progress items read from one node's live JSONL event log.

`read_progress` follows the log a node writes under its output_dir and turns the
few events a live terminal view needs (start, readiness, resume, committed
rounds, consensus distance, completion or failure) into typed items. Every other
event is ignored. Each record is validated against the model it was written
from (`telemetry.lifecycle` or `telemetry.evidence`); a record that does not
match is skipped. The CLI only formats these items.

`ProgressSink` delivers the same items to a callback while the node runs
(`Node.run(..., on_progress=...)`), parsed from the very records it writes to
the log, so a callback and `dromeus watch` always see the same progress.

A node restarted to resume a failed run appends to the same log, so a log can
hold a failure followed by a new start.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from typing import Annotated, TypeAlias, cast

from pydantic import Field, TypeAdapter, ValidationError

from dromeus.errors import ConfigError
from dromeus.telemetry.events import EventSink
from dromeus.telemetry.evidence import (
    ConsensusObservationEvidence,
    RoundMetricsEvidence,
    RunFailedEvidence,
)
from dromeus.telemetry.lifecycle import (
    FormationFailedRecord,
    NodeCompleteRecord,
    NodeReadyRecord,
    NodeStartRecord,
    ResumeStartedRecord,
    RunResumedRecord,
)

_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class NodeStarted:
    """The node started and checked its plan; it has not contacted the group yet."""

    run_id: str
    role: str  # "initiator" or "participant"
    num_rounds: int  # rounds in the plan


@dataclass(frozen=True, slots=True)
class NodeReady:
    """The group formed and agreed on the sealed run manifest."""

    run_id: str
    manifest_hash: str


@dataclass(frozen=True, slots=True)
class ResumeStarted:
    """The node is waiting for every member to restart."""

    run_id: str
    incarnation: int  # how many times this node has been restarted for the run


@dataclass(frozen=True, slots=True)
class RunResumed:
    """Every member restarted; training continues from `round_id`."""

    round_id: int


@dataclass(frozen=True, slots=True)
class RoundCommitted:
    """This node trained a round, exchanged its update and saved a checkpoint."""

    round_id: int  # counts from 0
    peer_id: str | None  # this round's peer; None: the node sat out the round
    local_loss: float | None  # training loss on this node's own records
    metrics: dict[str, float]  # the task's evaluation metrics, if it has any
    round_seconds: float
    encoded_bytes: int | None  # size of the update this node sent


@dataclass(frozen=True, slots=True)
class ConsensusMeasured:
    """How far apart the nodes' models were after `round_id`."""

    round_id: int
    normalized_rms: float


@dataclass(frozen=True, slots=True)
class RunCompleted:
    """Every round is committed."""

    committed_rounds: int


@dataclass(frozen=True, slots=True)
class RunFailed:
    """The run stopped with an error; `run` raises it next."""

    error: str
    round_id: int | None


Progress: TypeAlias = (
    NodeStarted
    | NodeReady
    | ResumeStarted
    | RunResumed
    | RoundCommitted
    | ConsensusMeasured
    | RunCompleted
    | RunFailed
)


NODE_STOPPED = "the node stopped without logging a result"


_ProgressRecord: TypeAlias = (
    NodeStartRecord
    | NodeReadyRecord
    | ResumeStartedRecord
    | RunResumedRecord
    | RoundMetricsEvidence
    | ConsensusObservationEvidence
    | NodeCompleteRecord
    | RunFailedEvidence
    | FormationFailedRecord
)
_PROGRESS_RECORD: TypeAdapter[_ProgressRecord] = TypeAdapter(
    Annotated[_ProgressRecord, Field(discriminator="event")]
)
_PROGRESS_EVENTS = frozenset(
    {
        "node_start",
        "node_ready",
        "resume_started",
        "run_resumed",
        "round_metrics",
        "consensus_observation",
        "node_complete",
        "run_failed",
        "formation_failed",
    }
)


def parse_progress(record: Mapping[str, object]) -> Progress | None:
    """Map one decoded log record to a progress item, or None if it is not one."""
    if record.get("event") not in _PROGRESS_EVENTS:
        return None
    try:
        parsed = _PROGRESS_RECORD.validate_json(json.dumps(record, allow_nan=False))
    except (TypeError, ValueError, ValidationError):
        return None
    match parsed:
        case NodeStartRecord():
            return NodeStarted(
                run_id=parsed.run_id, role=parsed.role, num_rounds=parsed.num_rounds
            )
        case NodeReadyRecord():
            return NodeReady(run_id=parsed.run_id, manifest_hash=parsed.manifest_hash)
        case ResumeStartedRecord():
            return ResumeStarted(run_id=parsed.run_id, incarnation=parsed.incarnation)
        case RunResumedRecord():
            return RunResumed(round_id=parsed.round_id)
        case RoundMetricsEvidence():
            return RoundCommitted(
                round_id=parsed.round_id,
                peer_id=parsed.peer_id,
                local_loss=parsed.local_loss,
                metrics=dict(parsed.evaluation_metrics),
                round_seconds=parsed.local_compute_seconds
                + parsed.peer_wait_seconds
                + parsed.transfer_seconds
                + parsed.mixing_seconds
                + parsed.evaluation_seconds,
                encoded_bytes=parsed.encoded_artifact_bytes,
            )
        case ConsensusObservationEvidence():
            return ConsensusMeasured(
                round_id=parsed.round_id, normalized_rms=parsed.normalized_rms
            )
        case NodeCompleteRecord():
            return RunCompleted(committed_rounds=parsed.committed_rounds)
        case RunFailedEvidence():
            return RunFailed(error=parsed.error, round_id=parsed.round_id)
        case FormationFailedRecord():
            return RunFailed(error=parsed.error, round_id=None)


def read_progress(
    path: Path,
    *,
    follow: bool,
    poll_seconds: float = 0.5,
    is_running: Callable[[], bool] | None = None,
) -> Iterator[Progress]:
    """Yield progress items from a node's JSONL log, in log order.

    With `follow=False` the existing file is read to its end. With `follow=True`
    the file may appear later and is polled like `tail -f`. The iterator stops
    right after `RunCompleted`. A `RunFailed` ends it only at the end of the
    log, since a restarted node continues the same log after a failure. A
    missing file raises `ConfigError` immediately when `follow=False`.

    When following, `is_running` is asked at the end of the log; once it
    returns False, the log is read once more and the stream ends. If the last
    start logged no result (a crash, a kill, an error before formation), a
    `RunFailed` saying so ends it. Without `is_running`, following ends at the
    end of the log after a failure.
    """
    if not follow and not path.is_file():
        raise _missing_log(path)
    return _stream(
        path, follow=follow, poll_seconds=poll_seconds, is_running=is_running
    )


def _stream(
    path: Path,
    *,
    follow: bool,
    poll_seconds: float,
    is_running: Callable[[], bool] | None,
) -> Iterator[Progress]:
    with _open_log(path, follow=follow, poll_seconds=poll_seconds) as handle:
        pending = b""
        node_stopped = False
        failed = False  # the latest start has logged a failure
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                if not follow:
                    return
                if node_stopped:
                    if not failed:
                        yield RunFailed(error=NODE_STOPPED, round_id=None)
                    return
                if is_running is None:
                    if failed:
                        return
                elif not is_running():
                    node_stopped = True  # read once more: it may have just logged
                    continue
                time.sleep(poll_seconds)
                continue
            # Newline bytes never occur inside a UTF-8 sequence, so each complete
            # line decodes on its own even when a chunk ends mid-character.
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                item = _parse_line(line)
                if item is None:
                    continue
                yield item
                if isinstance(item, RunCompleted):
                    return
                if isinstance(item, RunFailed | NodeStarted):
                    failed = isinstance(item, RunFailed)


def _open_log(path: Path, *, follow: bool, poll_seconds: float) -> BufferedReader:
    while True:
        try:
            return path.open("rb")
        except FileNotFoundError:
            if not follow:
                raise _missing_log(path) from None
            time.sleep(poll_seconds)


class ProgressSink:
    """An event sink that also hands each progress item to a callback.

    Records go to the wrapped sink (the node's event log) first. Items are then
    queued for one delivery thread, which calls the callback in log order, so a
    slow callback never delays training or the log. `close` waits until every
    queued item is delivered. If the callback raises, the traceback is printed
    to stderr once and the callback is not called again; the run continues.
    """

    def __init__(self, sink: EventSink, callback: Callable[[Progress], None]) -> None:
        self._sink = sink
        self._callback = callback
        self._queue: SimpleQueue[Progress | None] = SimpleQueue()
        self._thread = Thread(
            target=self._deliver, name="dromeus-progress", daemon=True
        )
        self._thread.start()

    def append(self, record: Mapping[str, object]) -> None:
        self._sink.append(record)
        item = parse_progress(record)
        if item is not None:
            self._queue.put(item)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()

    def _deliver(self) -> None:
        broken = False
        while (item := self._queue.get()) is not None:
            if broken:
                continue
            try:
                self._callback(item)
            except Exception:
                broken = True
                print(
                    "dromeus: on_progress raised; it will not be called again "
                    "(the run continues):",
                    file=sys.stderr,
                )
                traceback.print_exc(file=sys.stderr)


def _parse_line(line: bytes) -> Progress | None:
    try:
        value = cast(object, json.loads(line.decode("utf-8")))
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    return parse_progress(cast(dict[str, object], value))


def _missing_log(path: Path) -> ConfigError:
    return ConfigError(
        f"node event log not found: {path}; check that output_dir is right "
        "and that the node has started"
    )


__all__ = [
    "ConsensusMeasured",
    "NodeReady",
    "NodeStarted",
    "Progress",
    "ProgressSink",
    "ResumeStarted",
    "RoundCommitted",
    "RunCompleted",
    "RunFailed",
    "RunResumed",
    "parse_progress",
    "read_progress",
]
