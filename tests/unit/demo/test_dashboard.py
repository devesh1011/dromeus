"""The demo dashboard: agent records, collector checks and the page's data."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from demo.dashboard.agent import Sender, follow_records, run
from demo.dashboard.collector import Store, serve, summarize
from demo.dashboard.records import RecordError, check_record, to_record

TOKEN = "t" * 32
KEY = "a" * 64


def _round(round_id: int, loss: float, *, peer: str | None = KEY) -> dict[str, object]:
    return {
        "event": "round_metrics",
        "round_id": round_id,
        "peer_id": peer,
        "local_loss": loss,
        "evaluation_metrics": {"bits_per_byte": loss / 2},
        "local_compute_seconds": 1.5,
        "peer_wait_seconds": 0.5,
        "transfer_seconds": 0.0,
        "mixing_seconds": 0.0,
        "evaluation_seconds": 0.0,
        "encoded_artifact_bytes": 1000,
        "node_id": KEY,
        "local_data_path": "/home/someone/secret.npz",
    }


def _log(output_dir: Path, events: list[dict[str, object]]) -> None:
    path = output_dir / "logs" / "dromeus.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))


def _sent(record: dict[str, Any], node: str = "mac-1") -> dict[str, Any]:
    return {**record, "node": node, "region": "home", "time": 1.0}


def test_round_record_carries_no_key_path_or_message() -> None:
    record = to_record(_round(3, 2.5))
    assert record == {
        "kind": "round",
        "round": 3,
        "sat_out": False,
        "loss": 2.5,
        "metrics": {"bits_per_byte": 1.25},
        "round_seconds": 2.0,
        "bytes_sent": 1000,
    }
    failed = to_record({"event": "run_failed", "error": "RunError: /home/x", "round_id": 4})
    assert failed == {"kind": "failed", "round": 4}
    assert record is not None and failed is not None
    assert check_record(_sent(record)) and check_record(_sent(failed))


def test_events_the_page_does_not_show_are_skipped() -> None:
    assert to_record({"event": "transfer_chunk", "round_id": 1}) is None
    assert to_record({"event": "round_metrics"}) is None  # malformed


def test_divergence_record() -> None:
    event = {
        "event": "divergence_status",
        "detection_round": 7,
        "state": "suspect",
        "warning_active": True,
    }
    assert to_record(event) == {"kind": "divergence", "round": 7, "state": "suspect", "warning": True}


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "weights"},
        {"node": "../etc"},
        {"loss": float("nan")},
        {"secret": "x"},
        {"metrics": {"a b": 1.0}},
        {"round": -1},
    ],
)
def test_collector_refuses_records_of_another_shape(change: dict[str, object]) -> None:
    record = _sent(to_record(_round(1, 1.0)) or {})
    with pytest.raises(RecordError):
        check_record({**record, **change})


def test_summary_keeps_a_round_trained_again_after_a_resume_once() -> None:
    records = [
        _sent({"kind": "ready", "run_id": "demo"}),
        _sent(to_record(_round(0, 3.0)) or {}),
        _sent(to_record(_round(1, 2.0)) or {}),
        _sent({"kind": "failed", "round": 2}),
        _sent({"kind": "resumed", "round": 1}),
        _sent(to_record(_round(1, 1.9)) or {}),
        _sent({"kind": "consensus", "round": 1, "spread": 0.4}),
        _sent({"kind": "consensus", "round": 1, "spread": 0.2}, node="aws-1"),
    ]
    state = summarize(records)
    assert state["run_id"] == "demo"
    assert state["loss"]["mac-1"] == [(0, 3.0), (1, 1.9)]
    assert state["metrics"]["bits_per_byte"]["mac-1"] == [(0, 1.5), (1, 0.95)]
    assert state["consensus"] == [[1, pytest.approx(0.3)]]
    mac = next(n for n in state["nodes"] if n["node"] == "mac-1")
    assert (mac["status"], mac["round"], mac["rounds_committed"]) == ("training", 1, 2)
    assert mac["bytes_sent"] == 2000


def test_agent_follows_a_log_to_completion(tmp_path: Path) -> None:
    _log(
        tmp_path,
        [
            {"event": "node_start", "run_id": "demo", "role": "initiator"},
            _round(0, 3.0, peer=None),
            {"event": "node_complete", "committed_rounds": 1},
            _round(1, 9.0),  # after completion: not read
        ],
    )
    records = [r for r in follow_records(tmp_path / "logs" / "dromeus.jsonl") if r]
    assert [r["kind"] for r in records] == ["started", "round", "complete"]
    assert records[1]["sat_out"] is True


@pytest.fixture
def collector(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    path = tmp_path / "records.jsonl"
    server = serve(Store(path), TOKEN, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", path
    server.shutdown()
    server.server_close()


def test_agent_delivers_a_run_to_the_collector(
    tmp_path: Path, collector: tuple[str, Path]
) -> None:
    url, records_path = collector
    output_dir = tmp_path / "node"
    _log(
        output_dir,
        [
            {"event": "node_ready", "run_id": "demo", "manifest_hash": "b" * 64},
            _round(0, 3.0),
            {"event": "node_complete", "committed_rounds": 1},
        ],
    )
    run(output_dir, node="mac-1", region="home", sender=Sender(url, TOKEN), send_seconds=0, poll_seconds=0.01)
    with urllib.request.urlopen(f"{url}/api/state") as answer:
        state = json.load(answer)
    assert state["nodes"][0]["status"] == "complete"
    assert state["loss"] == {"mac-1": [[0, 3.0]]}
    assert len(records_path.read_text().splitlines()) == 3
    assert Store(records_path).state()["loss"] == {"mac-1": [(0, 3.0)]}
    with urllib.request.urlopen(url) as page:
        assert b"Dromeus live run" in page.read()


def test_collector_needs_the_token(collector: tuple[str, Path]) -> None:
    url, records_path = collector
    request = urllib.request.Request(
        f"{url}/api/records",
        data=json.dumps({"records": []}).encode(),
        headers={"Authorization": "Bearer wrong"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request)
    assert refused.value.code == 401
    assert not records_path.exists()


def test_records_wait_while_the_collector_is_down() -> None:
    sender = Sender("http://127.0.0.1:9", TOKEN, timeout=0.5)
    sender.pending.append(_sent({"kind": "ready", "run_id": "demo"}))
    assert sender.flush() is False
    assert len(sender.pending) == 1 and sender.last_error
