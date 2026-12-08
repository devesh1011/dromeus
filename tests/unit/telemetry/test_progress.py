from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import pytest

from dromeus.errors import ConfigError
from dromeus.telemetry.events import JsonlEventSink, event_record
from dromeus.telemetry.evidence import (
    ConsensusObservationEvidence,
    RoundMetricsEvidence,
    RunFailedEvidence,
    evidence_record,
)
from dromeus.telemetry.progress import (
    ConsensusMeasured,
    NodeReady,
    NodeStarted,
    Progress,
    ProgressSink,
    ResumeStarted,
    RoundCommitted,
    RunCompleted,
    RunFailed,
    RunResumed,
    parse_progress,
    read_progress,
)

RUN_ID = "run-1"
MANIFEST = "a" * 64


def _round_record(**updates: object) -> dict[str, object]:
    values: dict[str, object] = {
        "run_id": RUN_ID,
        "manifest_hash": MANIFEST,
        "node_id": "peer-0",
        "message_id": "metric-3",
        "peer_id": "peer-1",
        "round_id": 3,
        "local_loss": 0.75,
        "evaluation_metrics": {"loss": 0.6, "accuracy": 0.8},
        "local_compute_seconds": 1.25,
        "peer_wait_seconds": 0.5,
        "transfer_seconds": 0.2,
        "mixing_seconds": 0.01,
        "evaluation_seconds": 0.3,
        "retries": 2,
        "encoded_artifact_bytes": 4096,
    }
    values.update(updates)
    return evidence_record(RoundMetricsEvidence.model_validate(values))


def _without(record: Mapping[str, object], key: str) -> dict[str, object]:
    return {name: value for name, value in record.items() if name != key}


def _consensus_record() -> dict[str, object]:
    return evidence_record(
        ConsensusObservationEvidence.model_validate(
            {
                "run_id": RUN_ID,
                "manifest_hash": MANIFEST,
                "node_id": "peer-0",
                "message_id": "consensus-3",
                "round_id": 3,
                "normalized_rms": 0.25,
                "absolute_rms_spread": 0.5,
                "mean_sketch_norm": 2.0,
                "denominator_degenerate": False,
                "sketch_count": 3,
            }
        )
    )


def _line(record: Mapping[str, object]) -> bytes:
    return (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _log_path(output_dir: Path) -> Path:
    return output_dir / "logs" / "dromeus.jsonl"


def test_parse_maps_lifecycle_events() -> None:
    assert parse_progress(
        event_record("node_start", run_id=RUN_ID, role="peer", num_rounds=3)
    ) == NodeStarted(run_id=RUN_ID, role="peer", num_rounds=3)
    assert parse_progress(
        event_record("node_ready", run_id=RUN_ID, manifest_hash=MANIFEST, node_id="p0")
    ) == NodeReady(run_id=RUN_ID, manifest_hash=MANIFEST)
    assert parse_progress(
        event_record(
            "node_complete",
            run_id=RUN_ID,
            manifest_hash=MANIFEST,
            node_id="p0",
            committed_rounds=3,
        )
    ) == RunCompleted(committed_rounds=3)


def test_parse_maps_resume_events() -> None:
    assert parse_progress(
        event_record(
            "resume_started",
            run_id=RUN_ID,
            peer_id="p0",
            manifest_hash=MANIFEST,
            incarnation=2,
        )
    ) == ResumeStarted(run_id=RUN_ID, incarnation=2)
    assert parse_progress(
        event_record(
            "run_resumed",
            run_id=RUN_ID,
            manifest_hash=MANIFEST,
            node_id="p0",
            incarnation=2,
            round_id=4,
            prepared_round=4,
            prepared_kept=False,
        )
    ) == RunResumed(round_id=4)


def test_parse_round_metrics_sums_timing_and_keeps_fields() -> None:
    item = parse_progress(_round_record())

    assert isinstance(item, RoundCommitted)
    assert item.round_id == 3
    assert item.peer_id == "peer-1"
    assert item.local_loss == 0.75
    assert item.metrics == {"loss": 0.6, "accuracy": 0.8}
    assert item.round_seconds == pytest.approx(2.26)
    assert item.encoded_bytes == 4096


def test_parse_round_metrics_without_a_peer_is_a_round_sat_out() -> None:
    record = _round_record(peer_id=None, encoded_artifact_bytes=None)
    assert "peer_id" not in record

    item = parse_progress(record)

    assert isinstance(item, RoundCommitted)
    assert item.peer_id is None
    assert item.encoded_bytes is None


def test_parse_round_metrics_allows_absent_loss_and_bytes() -> None:
    record = _round_record(local_loss=None, encoded_artifact_bytes=None)
    item = parse_progress(record)

    assert isinstance(item, RoundCommitted)
    assert item.local_loss is None
    assert item.encoded_bytes is None
    assert item.metrics == {"loss": 0.6, "accuracy": 0.8}


def test_parse_accepts_integer_loss_as_float() -> None:
    record = _round_record()
    record["local_loss"] = 1

    item = parse_progress(record)

    assert isinstance(item, RoundCommitted)
    assert item.local_loss == 1.0
    assert isinstance(item.local_loss, float)


def test_parse_consensus_measured() -> None:
    assert parse_progress(_consensus_record()) == ConsensusMeasured(
        round_id=3, normalized_rms=0.25
    )


def test_parse_run_failed_from_run_or_formation_failure() -> None:
    run_failed = evidence_record(
        RunFailedEvidence.model_validate(
            {
                "run_id": RUN_ID,
                "manifest_hash": MANIFEST,
                "node_id": "peer-0",
                "message_id": "failure-3",
                "round_id": 3,
                "error_type": "PairCommitError",
                "error": "peer timed out",
            }
        )
    )
    formation_failed = event_record(
        "formation_failed",
        run_id=RUN_ID,
        error="formation control deadline exceeded",
    )

    assert parse_progress(run_failed) == RunFailed(error="peer timed out", round_id=3)
    assert parse_progress(formation_failed) == RunFailed(
        error="formation control deadline exceeded", round_id=None
    )


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(event_record("divergence_status", run_id=RUN_ID), id="noise"),
        pytest.param(event_record("round_metric", run_id=RUN_ID), id="typo-event"),
        pytest.param({"timestamp": "t"}, id="no-event"),
        pytest.param(
            event_record("node_start", run_id=RUN_ID), id="start-missing-role"
        ),
        pytest.param({**_round_record(), "round_id": True}, id="round-bool-is-not-int"),
        pytest.param({**_round_record(), "round_id": 3.0}, id="round-float"),
        pytest.param(
            _without(_round_record(), "local_compute_seconds"),
            id="round-missing-timing",
        ),
        pytest.param({**_round_record(), "local_loss": "0.7"}, id="loss-string"),
        pytest.param(
            {**_round_record(), "evaluation_metrics": {"loss": True}},
            id="metric-bool-value",
        ),
        pytest.param(
            {**_round_record(), "evaluation_metrics": ["loss"]},
            id="metrics-not-mapping",
        ),
        pytest.param(
            {**_round_record(), "encoded_artifact_bytes": "4096"},
            id="bytes-string",
        ),
        pytest.param({**_round_record(), "round_id": None}, id="round-null-id"),
        pytest.param(
            event_record("node_complete", run_id=RUN_ID, committed_rounds="3"),
            id="complete-string-count",
        ),
        pytest.param(
            _without(_consensus_record(), "normalized_rms"),
            id="consensus-missing-rms",
        ),
        pytest.param(
            event_record("formation_failed", run_id=RUN_ID, error=7),
            id="failure-error-not-string",
        ),
        pytest.param(
            {
                **evidence_record(
                    RunFailedEvidence.model_validate(
                        {
                            "run_id": RUN_ID,
                            "manifest_hash": MANIFEST,
                            "node_id": "peer-0",
                            "message_id": "failure-3",
                            "round_id": 3,
                            "error_type": "PairCommitError",
                            "error": "peer timed out",
                        }
                    )
                ),
                "round_id": "3",
            },
            id="failure-round-string",
        ),
    ],
)
def test_parse_ignores_unknown_and_malformed_records(
    record: Mapping[str, object],
) -> None:
    assert parse_progress(record) is None


def test_non_follow_read_stops_at_terminal_event_and_skips_noise(
    tmp_path: Path,
) -> None:
    path = _log_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(
        b"".join(
            [
                _line(event_record("node_start", run_id=RUN_ID, role="peer", num_rounds=3)),
                _line(event_record("divergence_status", run_id=RUN_ID)),
                b"not json\n",
                b"[1, 2]\n",
                b"\n",
                _line(_round_record()),
                _line(event_record("node_complete", run_id=RUN_ID, committed_rounds=1)),
                _line(_round_record(round_id=4)),
            ]
        )
    )

    items = list(read_progress(path, follow=False))

    assert items == [
        NodeStarted(run_id=RUN_ID, role="peer", num_rounds=3),
        RoundCommitted(
            round_id=3,
            peer_id="peer-1",
            local_loss=0.75,
            metrics={"loss": 0.6, "accuracy": 0.8},
            round_seconds=1.25 + 0.5 + 0.2 + 0.01 + 0.3,
            encoded_bytes=4096,
        ),
        RunCompleted(committed_rounds=1),
    ]


def test_non_follow_read_reaches_eof_without_terminal_event(tmp_path: Path) -> None:
    path = _log_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(
        _line(event_record("node_ready", run_id=RUN_ID, manifest_hash=MANIFEST))
    )

    assert list(read_progress(path, follow=False)) == [
        NodeReady(run_id=RUN_ID, manifest_hash=MANIFEST)
    ]


def test_non_follow_read_leaves_unterminated_last_line_unparsed(
    tmp_path: Path,
) -> None:
    path = _log_path(tmp_path)
    path.parent.mkdir(parents=True)
    complete = _line(event_record("node_start", run_id=RUN_ID, role="peer", num_rounds=3))
    partial = _line(_consensus_record())[:-1]
    path.write_bytes(complete + partial)

    assert list(read_progress(path, follow=False)) == [
        NodeStarted(run_id=RUN_ID, role="peer", num_rounds=3)
    ]


def test_missing_log_raises_config_error_naming_path(tmp_path: Path) -> None:
    path = _log_path(tmp_path / "absent-run")

    with pytest.raises(ConfigError, match="node event log not found") as info:
        read_progress(path, follow=False)

    assert str(path) in str(info.value)


def test_follow_waits_for_late_file_and_yields_items_split_across_writes(
    tmp_path: Path,
) -> None:
    path = _log_path(tmp_path)
    lines = [
        _line(event_record("node_start", run_id=RUN_ID, role="répliques", num_rounds=3)),
        b"not json\n",
        _line(event_record("node_ready", run_id=RUN_ID, manifest_hash=MANIFEST)),
        _line(_round_record()),
        _line(_consensus_record()),
        _line(event_record("node_complete", run_id=RUN_ID, committed_rounds=1)),
        _line(_round_record(round_id=4)),
    ]
    payload = b"".join(lines)
    # Cut inside the JSON, inside the two-byte "é", and inside the second line.
    utf8_cut = payload.index("é".encode("utf-8")) + 1
    cuts = [10, utf8_cut, len(lines[0]) + 3]
    pieces = [
        payload[start:end]
        for start, end in zip([0, *cuts], [*cuts, len(payload)], strict=True)
    ]

    received: list[Progress] = []
    errors: list[Exception] = []

    def write_late() -> None:
        try:
            time.sleep(0.05)
            path.parent.mkdir(parents=True)
            with path.open("ab") as handle:
                for piece in pieces:
                    handle.write(piece)
                    handle.flush()
                    time.sleep(0.02)
        except Exception as error:
            errors.append(error)

    def follow() -> None:
        try:
            received.extend(read_progress(path, follow=True, poll_seconds=0.01))
        except Exception as error:
            errors.append(error)

    writer = threading.Thread(target=write_late)
    reader = threading.Thread(target=follow)
    reader.start()
    writer.start()
    writer.join(timeout=5)
    reader.join(timeout=5)

    assert not writer.is_alive()
    assert not reader.is_alive(), "follow mode did not stop at node_complete"
    assert errors == []
    assert received == [
        NodeStarted(run_id=RUN_ID, role="répliques", num_rounds=3),
        NodeReady(run_id=RUN_ID, manifest_hash=MANIFEST),
        RoundCommitted(
            round_id=3,
            peer_id="peer-1",
            local_loss=0.75,
            metrics={"loss": 0.6, "accuracy": 0.8},
            round_seconds=1.25 + 0.5 + 0.2 + 0.01 + 0.3,
            encoded_bytes=4096,
        ),
        ConsensusMeasured(round_id=3, normalized_rms=0.25),
        RunCompleted(committed_rounds=1),
    ]


def test_follow_stops_when_the_node_exits_without_a_terminal_event(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dromeus.jsonl"
    path.write_text(
        json.dumps(event_record("node_start", run_id=RUN_ID, role="initiator", num_rounds=3)) + "\n"
    )

    items = list(
        read_progress(path, follow=True, poll_seconds=0.01, is_running=lambda: False)
    )

    assert items == [
        NodeStarted(run_id=RUN_ID, role="initiator", num_rounds=3),
        RunFailed(error="the node stopped without logging a result", round_id=None),
    ]


def test_follow_reads_what_the_node_logged_before_it_stopped(tmp_path: Path) -> None:
    path = tmp_path / "dromeus.jsonl"
    path.write_text("")
    calls = 0

    def is_running() -> bool:
        # The node writes its last record and exits between two polls.
        nonlocal calls
        calls += 1
        if calls == 1:
            with path.open("a") as handle:
                handle.write(json.dumps(_round_record()) + "\n")
        return False

    items = list(
        read_progress(path, follow=True, poll_seconds=0.01, is_running=is_running)
    )

    assert [type(item) for item in items] == [RoundCommitted, RunFailed]


def _failed_record(round_id: int = 3) -> dict[str, object]:
    return event_record("run_failed", run_id=RUN_ID, round_id=round_id, error="lost")


def test_read_continues_past_a_failure_when_the_node_restarted(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dromeus.jsonl"
    records = [
        event_record("node_start", run_id=RUN_ID, role="peer", num_rounds=3),
        _failed_record(),
        event_record("node_start", run_id=RUN_ID, role="peer", num_rounds=3),
        event_record("resume_started", run_id=RUN_ID, incarnation=1),
        event_record("run_resumed", run_id=RUN_ID, round_id=3),
        event_record("node_complete", run_id=RUN_ID, committed_rounds=5),
    ]
    path.write_bytes(b"".join(_line(record) for record in records))

    for follow in (False, True):
        items = list(
            read_progress(
                path, follow=follow, poll_seconds=0.01, is_running=lambda: True
            )
        )
        assert items == [
            NodeStarted(run_id=RUN_ID, role="peer", num_rounds=3),
            RunFailed(error="lost", round_id=3),
            NodeStarted(run_id=RUN_ID, role="peer", num_rounds=3),
            ResumeStarted(run_id=RUN_ID, incarnation=1),
            RunResumed(round_id=3),
            RunCompleted(committed_rounds=5),
        ]


def test_follow_ends_at_a_failure_once_the_node_stops(tmp_path: Path) -> None:
    path = tmp_path / "dromeus.jsonl"
    path.write_bytes(
        _line(event_record("node_start", run_id=RUN_ID, role="peer", num_rounds=3))
        + _line(_failed_record())
    )
    expected = [
        NodeStarted(run_id=RUN_ID, role="peer", num_rounds=3),
        RunFailed(error="lost", round_id=3),
    ]

    stopped = read_progress(
        path, follow=True, poll_seconds=0.01, is_running=lambda: False
    )
    assert list(stopped) == expected  # no "stopped without a result" after it
    assert list(read_progress(path, follow=True, poll_seconds=0.01)) == expected


def test_progress_sink_logs_every_record_and_delivers_progress_in_order(
    tmp_path: Path,
) -> None:
    log = _log_path(tmp_path)
    delivered: list[Progress] = []
    sink = ProgressSink(JsonlEventSink(log), delivered.append)
    records = [
        event_record("node_start", run_id=RUN_ID, role="initiator", num_rounds=3),
        event_record("transfer_begin", run_id=RUN_ID),  # logged, not progress
        _round_record(),
        event_record("node_complete", run_id=RUN_ID, committed_rounds=4),
    ]
    for record in records:
        sink.append(record)
    sink.close()

    assert [json.loads(line)["event"] for line in log.read_text().splitlines()] == [
        "node_start",
        "transfer_begin",
        "round_metrics",
        "node_complete",
    ]
    assert delivered == [
        NodeStarted(run_id=RUN_ID, role="initiator", num_rounds=3),
        parse_progress(_round_record()),
        RunCompleted(committed_rounds=4),
    ]


def test_progress_sink_never_lets_a_slow_callback_hold_up_the_log(
    tmp_path: Path,
) -> None:
    release = threading.Event()
    delivered: list[Progress] = []

    def slow(item: Progress) -> None:
        release.wait()
        delivered.append(item)

    log = _log_path(tmp_path)
    sink = ProgressSink(JsonlEventSink(log), slow)
    for round_id in range(3):
        sink.append(_round_record(round_id=round_id))
    assert len(log.read_text().splitlines()) == 3  # written while the callback waits
    release.set()
    sink.close()
    assert [cast_round(item).round_id for item in delivered] == [0, 1, 2]


def test_progress_sink_reports_a_failing_callback_once_and_keeps_logging(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[Progress] = []

    def broken(item: Progress) -> None:
        calls.append(item)
        raise ValueError("display bug")

    log = _log_path(tmp_path)
    sink = ProgressSink(JsonlEventSink(log), broken)
    for round_id in range(3):
        sink.append(_round_record(round_id=round_id))
    sink.close()

    assert len(calls) == 1
    assert len(log.read_text().splitlines()) == 3
    error = capsys.readouterr().err
    assert error.count("on_progress raised") == 1
    assert "ValueError: display bug" in error


def cast_round(item: Progress) -> RoundCommitted:
    assert isinstance(item, RoundCommitted)
    return item
