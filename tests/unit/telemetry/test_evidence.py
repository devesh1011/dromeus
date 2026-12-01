from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from dromeus.telemetry.events import JsonlEventSink, emit_event
from dromeus.telemetry.evidence import (
    ConsensusSketchSentEvidence,
    EvidenceError,
    EvidenceLog,
    EvidenceRecord,
    RoundMetricsEvidence,
    append_evidence,
    decode_evidence,
    encode_evidence,
    evidence_record,
)


class _FailingSink:
    def append(self, record: Mapping[str, object]) -> None:
        del record
        raise OSError("sink unavailable")


def _round_metrics(**updates: object) -> RoundMetricsEvidence:
    values: dict[str, object] = {
        "run_id": "run-1",
        "manifest_hash": "a" * 64,
        "node_id": "peer-0",
        "message_id": "metric-peer-0-3",
        "transfer_id": "transfer-3",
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
    }
    values.update(updates)
    return RoundMetricsEvidence.model_validate(values)


def test_typed_evidence_jsonl_round_trip_ignores_flexible_diagnostics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "node.jsonl"
    sink = JsonlEventSink(path)
    emit_event("debug_detail", sink=sink, run_id="run-1", detail="ignored")
    expected = _round_metrics()

    assert append_evidence(sink, expected)
    log = EvidenceLog.open(
        path,
        run_id="run-1",
        manifest_hash="a" * 64,
    )

    assert log.node_id == "peer-0"
    assert log.records == (expected,)
    assert decode_evidence(encode_evidence(expected)) == expected


def test_consensus_telemetry_bytes_are_separate_strict_evidence() -> None:
    record = ConsensusSketchSentEvidence(
        run_id="run-1",
        manifest_hash="a" * 64,
        node_id="peer-0",
        message_id="consensus-sketch-metric-peer0-3",
        round_id=3,
        payload_bytes=16 * 1024,
        recipient_count=15,
        successful_recipient_count=15,
        retry_count=1,
    )

    assert decode_evidence(encode_evidence(record)) == record


def test_round_metrics_accepts_negative_finite_local_loss() -> None:
    record = _round_metrics(local_loss=-2.5, evaluation_metrics={})
    assert decode_evidence(encode_evidence(record)) == record


def _invalid_records() -> tuple[dict[str, object], ...]:
    missing = evidence_record(_round_metrics())
    del missing["round_id"]
    return (
        missing,
        {**evidence_record(_round_metrics()), "unexpected": True},
        {**evidence_record(_round_metrics()), "round_id": "3"},
        {**evidence_record(_round_metrics()), "local_loss": float("nan")},
        {
            **evidence_record(_round_metrics()),
            "evaluation_metrics": {"loss": float("inf")},
        },
        {
            **evidence_record(_round_metrics()),
            "evaluation_metrics": {" ": 1.0},
        },
        {**evidence_record(_round_metrics()), "evaluation_loss": 0.6},
        {**evidence_record(_round_metrics()), "evidence_version": 2},
    )


@pytest.mark.parametrize("value", _invalid_records())
def test_strict_evidence_rejects_invalid_records(
    value: dict[str, object],
) -> None:
    with pytest.raises(EvidenceError):
        decode_evidence(json.dumps(value))


def test_known_evidence_event_without_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "node.jsonl"
    value = evidence_record(_round_metrics())
    del value["evidence_version"]
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(EvidenceError, match="invalid evidence"):
        EvidenceLog.open(
            path,
            run_id="run-1",
            manifest_hash="a" * 64,
        )


def test_evidence_log_rejects_identity_changes(tmp_path: Path) -> None:
    path = tmp_path / "node.jsonl"
    sink = JsonlEventSink(path)
    assert append_evidence(
        sink,
        _round_metrics(round_id=2, message_id="metric-peer-0-2"),
    )
    assert append_evidence(
        sink,
        _round_metrics(node_id="peer-1"),
    )

    with pytest.raises(EvidenceError, match="node id mismatch"):
        EvidenceLog.open(
            path,
            run_id="run-1",
            manifest_hash="a" * 64,
        )
    with pytest.raises(EvidenceError, match="run id mismatch"):
        EvidenceLog.open(
            path,
            run_id="other-run",
            manifest_hash="a" * 64,
        )


def test_evidence_log_rejects_duplicate_round_identity(tmp_path: Path) -> None:
    path = tmp_path / "node.jsonl"
    sink = JsonlEventSink(path)
    assert append_evidence(sink, _round_metrics())
    assert append_evidence(
        sink,
        _round_metrics(message_id="metric-peer-0-3-duplicate"),
    )

    with pytest.raises(EvidenceError, match="duplicate evidence round"):
        EvidenceLog.open(
            path,
            run_id="run-1",
            manifest_hash="a" * 64,
        )


def _transition(transition_id: int) -> EvidenceRecord:
    from dromeus.telemetry.evidence import DivergenceStatusEvidence

    return DivergenceStatusEvidence(
        run_id="run-1",
        manifest_hash="a" * 64,
        node_id="peer-0",
        policy_hash="b" * 64,
        threshold_set_id="test-v1",
        transition_id=transition_id,
        previous_state="warming_up",
        state="insufficient_data",
        warning_active=False,
        scale_warning=False,
        reason="collecting_window",
        source_round=3,
        detection_round=3,
        window_start=0,
        window_end=3,
        window_count=4,
        expected_participants=4,
        observed_participants=4,
        age_rounds=0,
        missing_rounds=0,
        measurement_channel="normalized",
        normalized_rms=0.8,
        absolute_rms_spread=0.8,
        mean_sketch_norm=1,
    )


def test_evidence_log_checks_each_resumed_process_separately(tmp_path: Path) -> None:
    """After a resume the detector restarts its IDs and a round may be redone."""
    path = tmp_path / "node.jsonl"
    sink = JsonlEventSink(path)
    for _ in range(2):
        assert append_evidence(sink, _round_metrics())
        assert append_evidence(sink, _transition(1))
        emit_event("run_resumed", run_id="run-1", round_id=3, sink=sink)

    log = EvidenceLog.open(path, run_id="run-1", manifest_hash="a" * 64)

    assert len(log.records) == 4
    assert append_evidence(sink, _transition(2))
    assert append_evidence(sink, _transition(1))
    with pytest.raises(EvidenceError, match="unordered detector transition"):
        EvidenceLog.open(path, run_id="run-1", manifest_hash="a" * 64)


def test_best_effort_evidence_write_contains_sink_failure() -> None:
    assert not append_evidence(_FailingSink(), _round_metrics())
    assert not append_evidence(None, _round_metrics())


def test_detector_evidence_round_trips_and_rejects_unknown_fields() -> None:
    from dromeus.telemetry.evidence import DivergenceStatusEvidence

    record = DivergenceStatusEvidence(
        run_id="test",
        manifest_hash="a" * 64,
        node_id="node",
        policy_hash="b" * 64,
        threshold_set_id="test-v1",
        transition_id=1,
        previous_state="warming_up",
        state="suspect",
        warning_active=False,
        scale_warning=False,
        reason="growth",
        source_round=3,
        detection_round=3,
        window_start=0,
        window_end=3,
        window_count=4,
        expected_participants=4,
        observed_participants=4,
        age_rounds=0,
        missing_rounds=0,
        measurement_channel="normalized",
        earlier_median=0.15,
        later_median=0.6,
        log_slope=0.69,
        normalized_rms=0.8,
        absolute_rms_spread=0.8,
        mean_sketch_norm=1,
    )
    assert decode_evidence(encode_evidence(record)) == record
    value = record.model_dump(mode="json")
    value["unaccounted_loss"] = 1
    with pytest.raises(EvidenceError):
        decode_evidence(json.dumps(value))


def test_consensus_observation_evidence_rejects_inconsistent_values() -> None:
    from dromeus.telemetry.evidence import ConsensusObservationEvidence

    value = dict(
        run_id="test",
        manifest_hash="a" * 64,
        node_id="node",
        message_id="m",
        round_id=0,
        normalized_rms=0.2,
        absolute_rms_spread=0.2 * (1 + 1e-12),
        mean_sketch_norm=1,
        denominator_degenerate=False,
        sketch_count=4,
    )
    record = ConsensusObservationEvidence.model_validate(value)
    assert decode_evidence(encode_evidence(record)) == record
    with pytest.raises(ValueError):
        ConsensusObservationEvidence.model_validate(
            dict(value, denominator_degenerate=True)
        )
    with pytest.raises(ValueError):
        ConsensusObservationEvidence.model_validate(dict(value, absolute_rms_spread=5))


def test_individual_distance_evidence_roundtrip_and_duplicate_rejection(
    tmp_path: Path,
) -> None:
    from dromeus.telemetry.evidence import NodeConsensusDistanceEvidence

    record = NodeConsensusDistanceEvidence(
        run_id="run-1",
        manifest_hash="a" * 64,
        node_id="peer-0",
        message_id="node-distance-0",
        round_id=0,
        absolute_distance=3,
        normalized_distance=3 / (3 + 1e-12),
        group_normalized_rms=1.2,
        mean_sketch_norm=3,
        denominator_degenerate=False,
        sketch_count=4,
    )
    assert decode_evidence(encode_evidence(record)) == record
    for update in (
        {"normalized_distance": 2},
        {"mean_sketch_norm": 0},
        {"denominator_degenerate": True},
        {"sketch_count": 0},
        {"group_normalized_rms": 0.1},
        {"absolute_distance": float("nan")},
    ):
        with pytest.raises(EvidenceError):
            decode_evidence(json.dumps({**evidence_record(record), **update}))
    path = tmp_path / "individual.jsonl"
    sink = JsonlEventSink(path)
    assert append_evidence(sink, record)
    assert EvidenceLog.open(path, run_id="run-1", manifest_hash="a" * 64).records == (
        record,
    )
    assert append_evidence(sink, record)
    with pytest.raises(EvidenceError, match="duplicate evidence round"):
        EvidenceLog.open(path, run_id="run-1", manifest_hash="a" * 64)
