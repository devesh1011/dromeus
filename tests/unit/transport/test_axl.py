import asyncio
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any, cast

import pytest

from dromeus.protocol.codec import encode_envelope
from dromeus.protocol.models import MessageType, create_envelope
from dromeus.transport.axl import (
    AXLBridgeConfig,
    AXLTransport,
    matches_yggdrasil_sender,
)
from dromeus.transport.interface import ReceivedBytes, TransportError


def test_yggdrasil_sender_identity_uses_known_bits_not_string_prefix() -> None:
    bridge_sender = "d5bcbd9608ae04b5a88dbafe46287" + "f" * 35
    actual_sender = "d5bcbd9608ae04b5a88dbafe4628672ed7d776c8fdef2857c3f09093d9ecbe0a"
    different_sender = (
        "d5bcbd9608ae04b5a88dbafe4628e72ed7d776c8fdef2857c3f09093d9ecbe0a"
    )

    assert matches_yggdrasil_sender(actual_sender, bridge_sender)
    assert not matches_yggdrasil_sender(different_sender, bridge_sender)


def test_yggdrasil_sender_accepts_valid_address_with_leading_zero_key_bits() -> None:
    actual_sender = "9c800afbc9caad915aaec9b2dd6be5bb53874a44e0993cfc325dacefed413bde"
    bridge_sender = "9c800afbc9caad915aaec9b2dd6b" + "f" * 36

    assert matches_yggdrasil_sender(actual_sender, bridge_sender)


def test_sender_resolution_retries_ambiguous_topology() -> None:
    bridge_sender = "d5bcbd9608ae04b5a88dbafe46287" + "f" * 35
    actual_sender = "d5bcbd9608ae04b5a88dbafe4628672ed7d776c8fdef2857c3f09093d9ecbe0a"
    ambiguous_sender = (
        "d5bcbd9608ae04b5a88dbafe4628672ed7d776c8fdef2857c3f09093d9ecbe0b"
    )
    transport = SequencedTopologyTransport(
        [
            {
                "peers": [
                    {"public_key": actual_sender},
                    {"public_key": ambiguous_sender},
                ]
            },
            {"peers": [{"public_key": actual_sender}]},
        ]
    )

    assert transport.resolve_sender(bridge_sender) == actual_sender


def test_sender_resolution_uses_claimed_sender_when_topology_stays_ambiguous() -> None:
    bridge_sender = "d5bcbd9608ae04b5a88dbafe46287" + "f" * 35
    actual_sender = "d5bcbd9608ae04b5a88dbafe4628672ed7d776c8fdef2857c3f09093d9ecbe0a"
    ambiguous_sender = (
        "d5bcbd9608ae04b5a88dbafe4628672ed7d776c8fdef2857c3f09093d9ecbe0b"
    )
    transport = SequencedTopologyTransport(
        [
            {
                "peers": [
                    {"public_key": actual_sender},
                    {"public_key": ambiguous_sender},
                ]
            },
        ]
    )
    payload = _envelope_from(actual_sender)

    assert transport.resolve_sender(bridge_sender, payload) == actual_sender


def test_topology_returns_raw_axl_snapshot() -> None:
    snapshot: dict[str, object] = {
        "our_public_key": "peer-0",
        "peers": [{"public_key": "peer-1"}],
    }
    transport = SequencedTopologyTransport([snapshot])

    assert asyncio.run(transport.topology()) == snapshot


class _Bridge(ThreadingHTTPServer):
    """A local stand-in for the AXL bridge that counts TCP connections."""

    def __init__(
        self, *, delay: float = 0.0, send_delay: float = 0.0, close_idle: bool = False
    ) -> None:
        self.connections = 0
        self.polls = 0
        self.queued: list[bytes] = []
        self.delay = delay
        self.send_delay = send_delay
        self.close_idle = close_idle
        super().__init__(("127.0.0.1", 0), _BridgeHandler)
        Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def get_request(self) -> tuple[socket.socket, Any]:
        self.connections += 1
        return super().get_request()


class _BridgeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, like AXL's Go server

    @property
    def bridge(self) -> _Bridge:
        return cast(_Bridge, self.server)

    def do_GET(self) -> None:
        time.sleep(self.bridge.delay)
        if self.path == "/topology":
            body = b'{"our_public_key": "local"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.bridge.queued:
            body = self.bridge.queued.pop(0)
            self.send_response(200)
            self.send_header("X-From-Peer-Id", "peer")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.bridge.polls += 1
            self.send_response(204)
            self.end_headers()
        # Close without telling the client, as a server dropping an idle
        # keep-alive connection does.
        self.close_connection = self.bridge.close_idle

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        # AXL answers `/send` only once the message is written to the peer.
        time.sleep(self.bridge.send_delay)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


def test_bridge_calls_reuse_one_connection() -> None:
    """Polling `/recv` must not open a TCP connection per call."""
    bridge = _Bridge()
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))

        async def poll() -> None:
            # Connections are kept per thread, and how many threads the default
            # executor starts depends on scheduling: on a loaded CI runner it
            # started more than this test once allowed. One thread makes the
            # count exact.
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(max_workers=1)
            )
            for _ in range(50):
                assert await transport.recv(0) is None
            await transport.send("peer", b"payload")
            assert (await transport.topology())["our_public_key"] == "local"

        asyncio.run(poll())
        assert bridge.connections == 1  # 52 calls on one thread, one connection
    finally:
        bridge.shutdown()


def test_bridge_reconnects_when_an_idle_connection_was_closed() -> None:
    bridge = _Bridge(close_idle=True)
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))

        async def poll() -> None:
            for _ in range(5):
                assert await transport.recv(0) is None

        asyncio.run(poll())
    finally:
        bridge.shutdown()


def test_idle_recv_waits_between_polls() -> None:
    """AXL answers an empty `/recv` at once; polling flat out burned a CPU core."""
    bridge = _Bridge()
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))
        time.sleep(0.1)  # past the active window: no message for a while
        started = time.monotonic()
        assert asyncio.run(transport.recv(0.5)) is None
        assert time.monotonic() - started >= 0.5
        # Pauses double from 1 ms to 20 ms: about 30 polls, not thousands.
        assert bridge.polls <= 60
    finally:
        bridge.shutdown()


def test_recv_returns_a_message_that_arrives_while_waiting() -> None:
    bridge = _Bridge()
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))
        transport._resolve_sender = lambda bridge_sender, payload=None: bridge_sender  # type: ignore[method-assign]

        async def run() -> tuple[ReceivedBytes | None, float]:
            receiving = asyncio.ensure_future(transport.recv(5.0))
            await asyncio.sleep(0.2)  # long enough to reach the longest pause
            bridge.queued.append(b"payload")
            arrived = time.monotonic()
            received = await receiving
            return received, time.monotonic() - arrived

        received, latency = asyncio.run(run())
        assert received is not None and received.payload == b"payload"
        assert latency < 0.1  # at most one longest pause, plus scheduling
    finally:
        bridge.shutdown()


def test_bridge_timeouts_are_transport_errors_not_empty_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AXL answers `/recv` at once, so a timeout may have cut off a message."""
    monkeypatch.setattr("dromeus.transport.axl.BRIDGE_TIMEOUT_SECONDS", 0.05)
    bridge = _Bridge(delay=0.3)
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))
        with pytest.raises(TransportError, match="recv"):
            asyncio.run(transport.recv(0.1))
        with pytest.raises(TransportError, match="topology"):
            asyncio.run(transport.topology())
    finally:
        bridge.shutdown()


def test_send_waits_as_long_as_the_message_takes_to_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow uplink is not a stuck bridge: the send limit grows with the size."""
    monkeypatch.setattr("dromeus.transport.axl.BRIDGE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        "dromeus.transport.axl.SLOWEST_UPLOAD_BYTES_PER_SECOND", 1024 * 1024
    )
    bridge = _Bridge(send_delay=0.3)
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))
        # 512 KiB at the slowest rate gets 0.05 s + 0.5 s.
        asyncio.run(transport.send("peer", b"x" * 512 * 1024))
        # A small message still gets little more than the base limit.
        with pytest.raises(TransportError, match="send"):
            asyncio.run(transport.send("peer", b"x"))
    finally:
        bridge.shutdown()


def test_long_send_limit_does_not_carry_over_to_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls share a connection per thread; each call sets its own limit."""
    monkeypatch.setattr("dromeus.transport.axl.BRIDGE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        "dromeus.transport.axl.SLOWEST_UPLOAD_BYTES_PER_SECOND", 1024 * 1024
    )
    bridge = _Bridge(delay=0.3, send_delay=0.3)
    try:
        transport = AXLTransport(AXLBridgeConfig(base_url=bridge.url))

        async def send_then_poll() -> None:
            asyncio.get_running_loop().set_default_executor(
                ThreadPoolExecutor(max_workers=1)
            )
            await transport.send("peer", b"x" * 512 * 1024)
            with pytest.raises(TransportError, match="recv"):
                await transport.recv(0.1)

        asyncio.run(send_then_poll())
        assert bridge.connections == 1  # the poll reused the send's connection
    finally:
        bridge.shutdown()


def test_unreachable_bridge_is_a_transport_error() -> None:
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    transport = AXLTransport(AXLBridgeConfig(base_url=f"http://127.0.0.1:{port}"))

    with pytest.raises(TransportError, match="send"):
        asyncio.run(transport.send("peer", b"payload"))
    with pytest.raises(TransportError, match="recv"):
        asyncio.run(transport.recv(0.1))


def test_sender_resolution_uses_header_matching_claim_absent_from_topology(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge_sender = "d5bcbd9608ae04b5a88dbafe46287" + "f" * 35
    actual_sender = "d5bcbd9608ae04b5a88dbafe4628672ed7d776c8fdef2857c3f09093d9ecbe0a"
    transport = SequencedTopologyTransport(
        [{"peers": [{"public_key": "a" * 64}]}]
    )
    payload = _envelope_from(actual_sender)

    def skip_sleep(_: float) -> None:
        return

    monkeypatch.setattr("dromeus.transport.axl.time.sleep", skip_sleep)

    assert transport.resolve_sender(bridge_sender, payload) == actual_sender


class SequencedTopologyTransport(AXLTransport):
    def __init__(self, topologies: list[dict[str, object]]) -> None:
        super().__init__(AXLBridgeConfig(base_url="http://127.0.0.1:0"))
        self._topologies = topologies

    def _load_topology(self) -> dict[str, object]:
        if len(self._topologies) > 1:
            return self._topologies.pop(0)
        return self._topologies[0]

    def resolve_sender(self, bridge_sender: str, payload: bytes | None = None) -> str:
        return self._resolve_sender(bridge_sender, payload)


def _envelope_from(sender: str) -> bytes:
    return encode_envelope(
        create_envelope(
            message_type=MessageType.READY,
            message_id="message-1",
            run_id="run-001",
            manifest_hash="a" * 64,
            sender_public_key=sender,
            algorithm_id="noloco",
            payload=b"",
        )
    )
