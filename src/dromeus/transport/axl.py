"""AXL HTTP bridge adapter."""

from __future__ import annotations

import asyncio
import http.client
import json
import threading
import time
from dataclasses import dataclass
from email.message import Message
from typing import cast
from urllib.parse import urlsplit

from dromeus.manifests.models import PublicKey
from dromeus.protocol.codec import ProtocolDecodeError, decode_envelope_sender
from dromeus.transport.interface import ReceivedBytes, TransportError


def matches_yggdrasil_sender(public_key: str, bridge_sender: str) -> bool:
    try:
        sender_value = int(bridge_sender, 16)
        key_value = int(public_key, 16)
    except ValueError:
        return False
    trailing_ones = 0
    value = sender_value
    while value & 1:
        trailing_ones += 1
        value >>= 1
    unknown_mask = (1 << trailing_ones) - 1
    return key_value | unknown_mask == sender_value


# How long one call to the local AXL bridge may take. AXL answers `/recv` at once
# (204 when nothing is queued), but its first `/send` on a new network takes about
# 3 s, so this bounds a slow bridge, not a wait for messages.
BRIDGE_TIMEOUT_SECONDS = 5.0

# AXL answers `/send` only after writing the whole message into a new connection
# to the peer, so a send lasts as long as its upload. A fixed limit failed 1 MiB
# chunks on a home uplink (up to 9.5 s each, 4 in flight), and a timed-out send
# keeps going inside AXL, so every retry added a duplicate to the busy link. A
# send therefore also gets the time to upload its message at this rate: the
# 256 KiB/s the default plan's transfer lifetime assumes for an artifact, shared
# by a window of 4 and halved for margin.
SLOWEST_UPLOAD_BYTES_PER_SECOND = 32 * 1024


def send_timeout_seconds(message_bytes: int) -> float:
    """How long a `/send` may take before the bridge counts as stuck."""
    return BRIDGE_TIMEOUT_SECONDS + message_bytes / SLOWEST_UPLOAD_BYTES_PER_SECOND


# AXL cannot hold `/recv` open until a message arrives, so `recv` polls. Polling
# flat out, an idle node made about 7,700 calls a second and used most of a CPU
# core. Pausing between every poll instead tripled message round trips (6.4 ms to
# 20 ms), because replies land a few milliseconds apart. So `recv` polls without
# pausing while messages are flowing, and only after the queue has been empty for
# `ACTIVE_POLL_SECONDS` pauses between polls, doubling up to the longest pause.
# The first message after a quiet spell waits at most that long.
ACTIVE_POLL_SECONDS = 0.05
IDLE_POLL_MIN_SECONDS = 0.001
IDLE_POLL_MAX_SECONDS = 0.02

_STALE_CONNECTION_ERRORS = (
    http.client.RemoteDisconnected,
    BrokenPipeError,
    ConnectionResetError,
)


class _BridgeConnections:
    """Persistent HTTP connections to the local AXL bridge, one per thread.

    The receive loop polls `/recv` continuously. A new TCP connection per call
    leaves each closed one in TIME_WAIT, and at hundreds of polls a second a few
    nodes on one machine exhaust its local ports; every bridge call then fails.
    Reusing connections keeps the port count flat.
    """

    def __init__(self, base_url: str) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or parts.hostname is None:
            raise ValueError(f"AXL bridge URL must be http://host:port: {base_url}")
        self._connection_type = (
            http.client.HTTPSConnection
            if parts.scheme == "https"
            else http.client.HTTPConnection
        )
        self._host = parts.hostname
        self._port = parts.port
        self._prefix = parts.path.rstrip("/")
        self._local = threading.local()

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, Message, bytes]:
        """Send one request; raises OSError or http.client.HTTPException.

        `timeout` defaults to `BRIDGE_TIMEOUT_SECONDS` and applies to this call
        only: the connection is shared with later calls on the same thread.
        """
        if timeout is None:
            timeout = BRIDGE_TIMEOUT_SECONDS
        while True:
            connection = cast(
                http.client.HTTPConnection | None,
                getattr(self._local, "connection", None),
            )
            reused = connection is not None
            if connection is None:
                connection = self._connection_type(
                    self._host, self._port, timeout=timeout
                )
                self._local.connection = connection
            else:
                connection.timeout = timeout
                if connection.sock is not None:
                    connection.sock.settimeout(timeout)
            try:
                connection.request(
                    method, self._prefix + path, body=body, headers=headers or {}
                )
                response = connection.getresponse()
                data = response.read()
            except _STALE_CONNECTION_ERRORS:
                self._close()
                if reused:
                    continue  # the bridge closed an idle connection; reconnect
                raise
            except BaseException:
                self._close()
                raise
            if response.will_close:
                self._close()
            return response.status, response.headers, data

    def _close(self) -> None:
        connection = getattr(self._local, "connection", None)
        self._local.connection = None
        if connection is not None:
            connection.close()


@dataclass(frozen=True)
class AXLBridgeConfig:
    base_url: str


class AXLTransport:
    """Async wrapper over the local AXL `/send`, `/recv`, and `/topology` bridge."""

    def __init__(self, config: AXLBridgeConfig) -> None:
        self._config = config
        self._bridge = _BridgeConnections(config.base_url)
        self._idle_pause = IDLE_POLL_MIN_SECONDS
        self._last_message_at = time.monotonic()
        self._cached_public_key: PublicKey | None = None

    async def local_public_key(self) -> PublicKey:
        if self._cached_public_key is None:
            self._cached_public_key = await self._request_public_key()
        return self._cached_public_key

    async def send(self, destination: PublicKey, payload: bytes) -> None:
        await self._post_send(destination, payload)

    async def recv(self, timeout_seconds: float) -> ReceivedBytes | None:
        """The next message, or None if none arrives within `timeout_seconds`."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        while True:
            received = await self._get_recv()
            if received is not None:
                self._last_message_at = time.monotonic()
                self._idle_pause = IDLE_POLL_MIN_SECONDS
                return received
            remaining = deadline - loop.time()
            if remaining <= 0:
                return None
            if time.monotonic() - self._last_message_at < ACTIVE_POLL_SECONDS:
                continue  # messages are flowing: the next one is likely moments away
            await asyncio.sleep(min(self._idle_pause, remaining))
            self._idle_pause = min(2 * self._idle_pause, IDLE_POLL_MAX_SECONDS)

    async def topology(self) -> dict[str, object]:
        """Return one raw local AXL topology snapshot off the event loop."""
        return await asyncio.to_thread(self._load_topology)

    async def _request_public_key(self) -> PublicKey:
        def load_topology() -> PublicKey:
            payload = self._load_topology()
            public_key = payload.get("our_public_key")
            if not isinstance(public_key, str):
                raise TransportError("AXL topology did not include our_public_key")
            return public_key

        return await asyncio.to_thread(load_topology)

    def _load_topology(self) -> dict[str, object]:
        try:
            status, _, body = self._bridge.request("GET", "/topology")
        except (OSError, http.client.HTTPException) as error:
            raise TransportError("failed to query AXL topology") from error
        if status != 200:
            raise TransportError(f"failed to query AXL topology: HTTP {status}")
        payload = cast(object, json.loads(body))
        if not isinstance(payload, dict):
            raise TransportError("AXL topology response was not an object")
        return cast(dict[str, object], payload)

    def _resolve_sender(
        self, bridge_sender: str, payload: bytes | None = None
    ) -> PublicKey:
        claimed_sender = _payload_sender(payload)
        if claimed_sender is not None and matches_yggdrasil_sender(
            claimed_sender, bridge_sender
        ):
            return claimed_sender
        candidates: set[str] = set()
        for attempt in range(20):
            topology = self._load_topology()
            candidates.clear()
            for section in ("peers", "tree"):
                entries = topology.get(section)
                if not isinstance(entries, list):
                    continue
                for entry in cast(list[object], entries):
                    if isinstance(entry, dict):
                        public_key = cast(dict[object, object], entry).get("public_key")
                        if isinstance(public_key, str):
                            candidates.add(public_key)
            if bridge_sender in candidates:
                return bridge_sender
            matches = [
                key
                for key in candidates
                if matches_yggdrasil_sender(key, bridge_sender)
            ]
            if len(matches) == 1:
                return matches[0]
            if attempt < 19:
                time.sleep(0.1)
        raise TransportError(
            "AXL sender header did not resolve uniquely "
            f"from {len(candidates)} topology keys"
        )

    async def _post_send(self, destination: PublicKey, payload: bytes) -> None:
        def send_request() -> None:
            try:
                status, _, _ = self._bridge.request(
                    "POST",
                    "/send",
                    body=payload,
                    headers={"X-Destination-Peer-Id": destination},
                    timeout=send_timeout_seconds(len(payload)),
                )
            except (OSError, http.client.HTTPException) as error:
                # A timed-out send may still have been delivered; a retry is safe
                # because receivers drop repeated message ids.
                raise TransportError("AXL send failed") from error
            if not 200 <= status < 300:
                raise TransportError(f"AXL send failed: HTTP {status}")

        await asyncio.to_thread(send_request)

    async def _get_recv(self) -> ReceivedBytes | None:
        def recv_request() -> ReceivedBytes | None:
            try:
                # AXL never holds `/recv` open, so a timeout can only cut off a
                # message AXL has already dequeued: report it, never drop it as
                # an empty poll.
                status, headers, body = self._bridge.request("GET", "/recv")
            except (OSError, http.client.HTTPException) as error:
                raise TransportError("AXL recv failed") from error
            if status == 204:
                return None
            if status != 200:
                raise TransportError(f"AXL recv failed: HTTP {status}")
            bridge_sender = headers.get("X-From-Peer-Id")
            if bridge_sender is None:
                raise TransportError("AXL recv response missing sender header")
            return ReceivedBytes(
                sender_public_key=self._resolve_sender(bridge_sender, body),
                payload=body,
            )

        return await asyncio.to_thread(recv_request)


def _payload_sender(payload: bytes | None) -> str | None:
    if payload is None:
        return None
    try:
        return decode_envelope_sender(payload, max_payload_bytes=len(payload))
    except (ValueError, ProtocolDecodeError):
        return None
