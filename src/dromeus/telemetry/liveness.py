"""Whether a node process is running in an output directory.

A running node holds an exclusive lock on `output_dir/node.lock`. The operating
system releases the lock when the process ends, however it ends, so a reader of
the node's log can tell a live node from one that stopped without logging a
result. The same lock keeps two nodes from sharing one output directory.
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from dromeus.errors import ConfigError


def node_lock_path(output_dir: Path) -> Path:
    return output_dir / "node.lock"


@contextmanager
def hold_node_lock(output_dir: Path) -> Generator[None, None, None]:
    """Mark a node as running in `output_dir` until the block exits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(node_lock_path(output_dir), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ConfigError(
                f"another node is already running in output_dir {output_dir}"
            ) from None
        yield
    finally:
        os.close(descriptor)  # closing the descriptor releases the lock


def node_is_running(output_dir: Path) -> bool:
    """Whether a node currently holds the lock on `output_dir`."""
    try:
        descriptor = os.open(node_lock_path(output_dir), os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False
