"""Send one node's progress to the demo dashboard.

Run it beside a node, on the same machine, for as long as the node runs:

    python -m demo.dashboard.agent --output-dir run --node mac-1 --region home \\
        --collector http://COLLECTOR:8080 --token-file dashboard-token

It follows the node's event log (`<output_dir>/logs/dromeus.jsonl`) from the
start, turns each event the dashboard shows into a redacted record (see
`records.py`) and posts them in batches. It only reads the log: the node never
waits for it, and the run is the same with or without it. If the collector is
unreachable, records wait in memory and are sent when it answers again. It
keeps following across a failure and a restart to resume, and exits after the
node logs that it completed and every record has been delivered.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

from dromeus.telemetry.events import event_log_path

from demo.dashboard.records import LABEL, Record, to_record

BATCH_LIMIT = 200


def follow_records(
    log: Path,
    *,
    poll_seconds: float = 0.5,
    keep_going: Callable[[], bool] = lambda: True,
) -> Iterator[Record | None]:
    """Yield a record per dashboard event; None whenever the log has no new line.

    Stops after a `complete` record, or when `keep_going` returns False.
    """
    while not log.is_file():
        if not keep_going():
            return
        yield None
        time.sleep(poll_seconds)
    with log.open("rb") as handle:
        pending = b""
        while keep_going():
            chunk = handle.read(64 * 1024)
            if not chunk:
                yield None
                time.sleep(poll_seconds)
                continue
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                record = _record(line)
                if record is None:
                    continue
                yield record
                if record["kind"] == "complete":
                    return


def _record(line: bytes) -> Record | None:
    try:
        value = cast(object, json.loads(line.decode("utf-8")))
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    return to_record(cast(dict[str, object], value))


class Sender:
    """Posts batches of records to the collector; keeps them until one succeeds."""

    def __init__(self, collector: str, token: str, *, timeout: float = 10.0) -> None:
        self._url = collector.rstrip("/") + "/api/records"
        self._token = token
        self._timeout = timeout
        self.pending: list[Record] = []
        self.last_error: str | None = None

    def flush(self) -> bool:
        """Send what is pending; True when nothing is left."""
        while self.pending:
            batch = self.pending[:BATCH_LIMIT]
            request = urllib.request.Request(
                self._url,
                data=json.dumps({"records": batch}, allow_nan=False).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self._token}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as answer:
                    answer.read()
            except urllib.error.HTTPError as error:
                if error.code in (400, 401, 413):
                    raise SystemExit(
                        f"collector refused the records ({error.code}): "
                        f"{error.read().decode(errors='replace')[:200]}"
                    ) from None
                self.last_error = f"HTTP {error.code}"
                return False
            except (urllib.error.URLError, OSError) as error:
                self.last_error = str(error)
                return False
            del self.pending[: len(batch)]
            self.last_error = None
        return True


def run(
    output_dir: Path,
    *,
    node: str,
    region: str,
    sender: Sender,
    send_seconds: float = 2.0,
    poll_seconds: float = 0.5,
) -> None:
    last_send = 0.0
    reported: str | None = None
    for record in follow_records(event_log_path(output_dir), poll_seconds=poll_seconds):
        if record is not None:
            sender.pending.append(
                {**record, "node": node, "region": region, "time": time.time()}
            )
        if sender.pending and time.monotonic() - last_send >= send_seconds:
            last_send = time.monotonic()
            sender.flush()
            if sender.last_error != reported:
                reported = sender.last_error
                print(
                    f"collector unreachable, will retry: {reported}"
                    if reported
                    else "collector reachable again",
                    file=sys.stderr,
                )
    while not sender.flush():  # the node completed: deliver the rest
        time.sleep(send_seconds)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--node", required=True, help="name shown on the dashboard")
    parser.add_argument("--region", required=True, help="region shown on the dashboard")
    parser.add_argument("--collector", required=True, help="collector URL")
    parser.add_argument("--token-file", type=Path, required=True)
    args = parser.parse_args(argv)
    for name in ("node", "region"):
        if not LABEL.match(getattr(args, name)):
            parser.error(f"--{name}: 1-40 letters, digits, spaces, '.', '_' or '-'")
    token = args.token_file.read_text().strip()
    try:
        run(
            args.output_dir,
            node=args.node,
            region=args.region,
            sender=Sender(args.collector, token),
        )
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
