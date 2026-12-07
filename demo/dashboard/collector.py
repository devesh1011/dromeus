"""Collect dashboard records from every node's agent and serve the public page.

    python -m demo.dashboard.collector --records run-records.jsonl \\
        --token-file dashboard-token --port 8080

Agents post records with the shared token; anyone can read the page (`/`) and
its data (`/api/state`). Every accepted record is appended to the records
file, which is reloaded at start, so a restarted collector keeps the run's
history and the file doubles as the recording. Use one records file per run.

The page shows each node's training loss and evaluation metrics per round, the
group's consensus spread, and a table of nodes. When a node trains a round
again after a resume, its later value replaces the earlier one.
"""

from __future__ import annotations

import argparse
import hmac
import json
import threading
from collections.abc import Iterable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import fmean
from typing import Any, cast

from demo.dashboard.records import Record, RecordError, check_record

MAX_BODY_BYTES = 1024 * 1024
PAGE = Path(__file__).with_name("page.html")

_STATUS = {
    "started": "forming",
    "ready": "training",
    "resumed": "training",
    "round": "training",
    "consensus": "training",
    "divergence": "training",
    "resume_wait": "waiting for restart",
    "failed": "stopped",
    "complete": "complete",
}


def summarize(records: Iterable[Record]) -> dict[str, Any]:
    """The page's data: per-node series, the group's spread and a node table."""
    nodes: dict[str, dict[str, Any]] = {}
    loss: dict[str, dict[int, float]] = {}
    metrics: dict[str, dict[str, dict[int, float]]] = {}
    spread: dict[int, dict[str, float]] = {}
    run_id: str | None = None
    for record in records:
        name = record["node"]
        node = nodes.setdefault(
            name,
            {
                "node": name,
                "region": record["region"],
                "status": "forming",
                "round": None,
                "rounds": {},
                "warning": False,
                "divergence": None,
                "last_seen": 0.0,
            },
        )
        node["region"] = record["region"]
        node["last_seen"] = max(node["last_seen"], record["time"])
        kind = record["kind"]
        if kind != "consensus" and kind != "divergence":
            node["status"] = _STATUS[kind]
        if kind in ("started", "ready"):
            run_id = record["run_id"]
        elif kind == "round":
            round_id = record["round"]
            node["rounds"][round_id] = record
            node["round"] = round_id
            if record["loss"] is not None:
                loss.setdefault(name, {})[round_id] = record["loss"]
            for metric, value in record["metrics"].items():
                metrics.setdefault(metric, {}).setdefault(name, {})[round_id] = value
        elif kind == "consensus":
            spread.setdefault(record["round"], {})[name] = record["spread"]
        elif kind == "divergence":
            node["divergence"] = record["state"]
            node["warning"] = record["warning"]
        elif kind == "complete":
            node["round"] = max(node["round"] or 0, record["committed_rounds"] - 1)
    table: list[dict[str, Any]] = []
    for node in nodes.values():
        rounds: dict[int, Record] = node.pop("rounds")
        last = rounds[max(rounds)] if rounds else None
        node["rounds_committed"] = len(rounds)
        node["round_seconds"] = last["round_seconds"] if last else None
        node["bytes_sent"] = sum(r["bytes_sent"] or 0 for r in rounds.values())
        table.append(node)
    return {
        "run_id": run_id,
        "nodes": table,
        "loss": {name: sorted(series.items()) for name, series in loss.items()},
        "metrics": {
            metric: {name: sorted(series.items()) for name, series in by_node.items()}
            for metric, by_node in sorted(metrics.items())
        },
        "consensus": [
            [round_id, fmean(values.values())]
            for round_id, values in sorted(spread.items())
        ],
    }


class Store:
    """Accepted records, in memory and appended to the records file."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._records: list[Record] = []
        if path.is_file():
            for line in path.read_text().splitlines():
                if line.strip():
                    self._records.append(check_record(json.loads(line)))
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, records: list[Record]) -> None:
        lines = "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n" for r in records)
        with self._lock:
            with self._path.open("a") as handle:
                handle.write(lines)
            self._records.extend(records)

    def state(self) -> dict[str, Any]:
        with self._lock:
            records = list(self._records)
        return summarize(records)


def make_handler(store: Store, token: str) -> type[BaseHTTPRequestHandler]:
    expected = f"Bearer {token}".encode()

    class Handler(BaseHTTPRequestHandler):
        server_version = "dromeus-demo"

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                body = json.dumps(store.state(), allow_nan=False).encode()
                self._send(HTTPStatus.OK, body, "application/json")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path != "/api/records":
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                return
            given = (self.headers.get("Authorization") or "").encode()
            if not hmac.compare_digest(given, expected):
                self._send(HTTPStatus.UNAUTHORIZED, b"bad token", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY_BYTES:
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, b"body too large", "text/plain")
                return
            try:
                body = cast(object, json.loads(self.rfile.read(length)))
                if not isinstance(body, dict):
                    raise RecordError("body must be an object")
                raw = cast(dict[str, object], body).get("records")
                if not isinstance(raw, list):
                    raise RecordError("records must be a list")
                records = [check_record(item) for item in cast(list[object], raw)]
            except (ValueError, RecordError) as error:
                self._send(HTTPStatus.BAD_REQUEST, str(error).encode(), "text/plain")
                return
            store.add(records)
            self._send(HTTPStatus.OK, b'{"accepted":%d}' % len(records), "application/json")

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass  # keep the terminal for errors

    return Handler


def serve(store: Store, token: str, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(store, token))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    token = args.token_file.read_text().strip()
    if len(token) < 16:
        parser.error("the token must be at least 16 characters")
    server = serve(Store(args.records), token, args.host, args.port)
    print(f"dashboard on http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
