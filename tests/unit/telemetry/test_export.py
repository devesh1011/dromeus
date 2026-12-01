from __future__ import annotations

import json
from datetime import datetime

from dromeus.telemetry.events import event_record
from dromeus.telemetry.evidence import (
    ConsensusObservationEvidence,
    DivergenceStatusEvidence,
    NodeConsensusDistanceEvidence,
    RoundMetricsEvidence,
    RunFailedEvidence,
    TransferMessageSentEvidence,
    evidence_record,
)
from dromeus.telemetry.export import (
    ConsensusExport,
    DivergenceExport,
    NodeCompleteExport,
    NodeDistanceExport,
    NodeFailedExport,
    NodeReadyExport,
    RoundExport,
    export_json,
    export_record,
)

RUN_ID = "run-1"
MANIFEST = "a" * 64
NODE = "0123456789abcdef" * 4
PEER = "fedcba9876543210" * 4
COMMON: dict[str, object] = {
    "run_id": RUN_ID,
    "manifest_hash": MANIFEST,
    "node_id": NODE,
}


def _round_record() -> dict[str, object]:
    return evidence_record(
        RoundMetricsEvidence.model_validate(
            {
                **COMMON,
                "message_id": "metric-3",
                "peer_id": PEER,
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
        )
    )


def _failure_record() -> dict[str, object]:
    return evidence_record(
        RunFailedEvidence.model_validate(
            {
                **COMMON,
                "message_id": "run-failed-0",
                "round_id": 0,
                "error_type": "TransportError",
                "error": "cannot reach /Users/someone/private/axl.sock",
            }
        )
    )


def test_round_metrics_export_with_short_keys_and_summed_time() -> None:
    exported = export_record(_round_record())

    assert isinstance(exported, RoundExport)
    assert exported.node == NODE[:8]
    assert exported.peer == PEER[:8]
    assert exported.round == 3
    assert exported.local_loss == 0.75
    assert exported.evaluation_metrics == {"loss": 0.6, "accuracy": 0.8}
    assert exported.round_seconds == 2.26
    assert exported.bytes_sent == 4096
    assert exported.retries == 2


def test_round_sat_out_exports_without_a_peer() -> None:
    record = {**_round_record()}
    del record["peer_id"]
    del record["encoded_artifact_bytes"]

    exported = export_record(record)

    assert isinstance(exported, RoundExport)
    assert exported.peer is None
    assert exported.bytes_sent is None
    assert export_json(exported)["peer"] is None


def test_consensus_spread_and_node_distance_export_per_round() -> None:
    spread = evidence_record(
        ConsensusObservationEvidence.model_validate(
            {
                **COMMON,
                "message_id": "consensus-observation-3",
                "round_id": 3,
                "normalized_rms": 0.25,
                "absolute_rms_spread": 0.5,
                "mean_sketch_norm": 2.0,
                "denominator_degenerate": False,
                "sketch_count": 4,
            }
        )
    )
    distance = evidence_record(
        NodeConsensusDistanceEvidence.model_validate(
            {
                **COMMON,
                "message_id": "node-consensus-distance-3",
                "round_id": 3,
                "absolute_distance": 0.2,
                "normalized_distance": 0.2 / (2.0 + 1e-12),
                "group_normalized_rms": 0.25,
                "mean_sketch_norm": 2.0,
                "denominator_degenerate": False,
                "sketch_count": 4,
            }
        )
    )

    assert export_record(spread) == ConsensusExport(
        timestamp=datetime.fromisoformat(str(spread["timestamp"])),
        run_id=RUN_ID,
        node=NODE[:8],
        round=3,
        group_spread=0.25,
    )
    exported = export_record(distance)
    assert isinstance(exported, NodeDistanceExport)
    assert exported.round == 3
    assert abs(exported.distance - 0.1) < 1e-9


def test_divergence_transition_exports_state_and_warning() -> None:
    record = evidence_record(
        DivergenceStatusEvidence(
            run_id=RUN_ID,
            manifest_hash=MANIFEST,
            node_id=NODE,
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
        )
    )

    exported = export_record(record)

    assert isinstance(exported, DivergenceExport)
    assert (exported.round, exported.state, exported.warning, exported.reason) == (
        3,
        "suspect",
        False,
        "growth",
    )


def test_lifecycle_events_export() -> None:
    ready = export_record(
        event_record("node_ready", run_id=RUN_ID, manifest_hash=MANIFEST, node_id=NODE)
    )
    complete = export_record(
        event_record(
            "node_complete",
            run_id=RUN_ID,
            manifest_hash=MANIFEST,
            node_id=NODE,
            committed_rounds=20,
        )
    )

    assert isinstance(ready, NodeReadyExport)
    assert (ready.node, ready.manifest_hash) == (NODE[:8], MANIFEST)
    assert isinstance(complete, NodeCompleteExport)
    assert complete.committed_rounds == 20


def test_failure_exports_its_type_but_not_its_message() -> None:
    exported = export_record(_failure_record())

    assert isinstance(exported, NodeFailedExport)
    assert exported.error_type == "TransportError"
    assert "private" not in json.dumps(export_json(exported))


def test_exported_json_has_no_full_keys() -> None:
    for record in (_round_record(), _failure_record()):
        exported = export_record(record)
        assert exported is not None
        text = json.dumps(export_json(exported))
        assert NODE not in text
        assert PEER not in text
        assert export_json(exported)["export_version"] == 1


def test_other_and_malformed_events_are_not_exported() -> None:
    transfer = evidence_record(
        TransferMessageSentEvidence.model_validate(
            {
                **COMMON,
                "message_id": "m-1",
                "peer_id": PEER,
                "message_type": "outer_update",
                "payload_bytes": 10,
                "queue_seconds": 0.0,
                "send_seconds": 0.1,
                "retry_count": 0,
                "completion_seconds": 0.1,
            }
        )
    )
    broken_round = {**_round_record(), "retries": -1}

    for record in (
        event_record("node_start", run_id=RUN_ID, role="peer"),
        event_record("formation_failed", run_id=RUN_ID, error="no quorum"),
        event_record("node_ready", run_id=RUN_ID, manifest_hash=MANIFEST),
        event_record("node_complete", run_id=RUN_ID, node_id=NODE),
        {"event": "node_ready", "run_id": RUN_ID, "node_id": NODE},
        transfer,
        broken_round,
        {"event": "round_metrics", "value": float("nan")},
        {},
    ):
        assert export_record(record) is None
