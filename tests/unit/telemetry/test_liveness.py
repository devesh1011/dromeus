from __future__ import annotations

from pathlib import Path

import pytest

from dromeus.errors import ConfigError
from dromeus.telemetry.liveness import hold_node_lock, node_is_running


def test_node_is_running_only_while_it_holds_the_lock(tmp_path: Path) -> None:
    output_dir = tmp_path / "run"
    assert not node_is_running(output_dir)

    with hold_node_lock(output_dir):
        assert node_is_running(output_dir)

    assert not node_is_running(output_dir)


def test_a_second_node_cannot_use_a_running_nodes_output_dir(tmp_path: Path) -> None:
    with hold_node_lock(tmp_path), pytest.raises(ConfigError, match="already running"):
        with hold_node_lock(tmp_path):
            pass

    with hold_node_lock(tmp_path):  # free again once the first node stops
        pass
