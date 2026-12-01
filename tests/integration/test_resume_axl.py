"""A node killed mid-run over real AXL: the run finishes after every node restarts.

Four `dromeus run` processes train over local AXL. One is killed with SIGKILL
after it commits a round, so it logs nothing and sends no failure; its peers
time out and stop. Then all four are started again with the same commands and
must finish every round of the same run.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
from support.application_fixture import FIXTURE_TRANSPORT, application_draft, local_file
from support.local_axl import (
    AXL_SKIP_REASON,
    LocalAXLNode,
    axl_binary,
    local_axl_cluster,
)
from support.paths import REPO_ROOT

from dromeus.node import NodeConfig, NodeRole
from dromeus.persistence.archive import RunArchive
from dromeus.persistence.run_store import RunStore, RunStoreError

pytestmark = pytest.mark.skipif(axl_binary() is None, reason=AXL_SKIP_REASON)

NODES = 4
ROUNDS = 12
VICTIM = 1
KILL_AFTER_ROUND = 2


class Group:
    """Starts `dromeus run` for every node with the same config each time."""

    def __init__(self, root: Path, nodes: tuple[LocalAXLNode, ...]) -> None:
        self.root = root
        self.starts = 0
        python_path = os.pathsep.join((str(REPO_ROOT), str(REPO_ROOT / "tests")))
        if inherited := os.environ.get("PYTHONPATH"):
            python_path += os.pathsep + inherited
        self.python_path = python_path
        self.config_paths: list[Path] = []
        for rank, node in enumerate(nodes):
            config = NodeConfig(
                role=NodeRole.INITIATOR if rank == 0 else NodeRole.PARTICIPANT,
                plan_path=root / "plan.json",
                axl_bridge_url=node.bridge_url,
                output_dir=self.output_dir(rank),
                invitation_path=root / "invitation.json",
                invitation_timeout_seconds=60,
            )
            path = root / f"node-{rank}.json"
            path.write_text(config.model_dump_json())
            self.config_paths.append(path)

    def output_dir(self, rank: int) -> Path:
        return self.root / f"node-{rank}"

    async def start(self) -> list[asyncio.subprocess.Process]:
        self.starts += 1
        processes: list[asyncio.subprocess.Process] = []
        for rank, config_path in enumerate(self.config_paths):
            env = dict(
                os.environ,
                DROMEUS_LOCAL_DATA=str(
                    local_file(self.root / f"data-{rank}.npz", rank)
                ),
                PYTHONPATH=self.python_path,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            log = self.root / f"python-{rank}-start-{self.starts}.log"
            with log.open("wb") as handle:
                processes.append(
                    await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "dromeus",
                        "run",
                        "--config",
                        str(config_path),
                        "--task",
                        "examples.custom_training:setup",
                        cwd=REPO_ROOT,
                        env=env,
                        stdout=handle,
                        stderr=asyncio.subprocess.STDOUT,
                    )
                )
        return processes

    def logs(self, start: int) -> dict[int, str]:
        return {
            rank: (self.root / f"python-{rank}-start-{start}.log").read_text()
            for rank in range(NODES)
        }

    def committed_round(self, rank: int) -> int:
        try:
            return (
                RunStore(self.output_dir(rank) / "run-store")
                .load_state()
                .committed_round
            )
        except (RunStoreError, OSError):
            return -1


def _events(output_dir: Path) -> list[dict[str, object]]:
    path = output_dir / "logs" / "dromeus.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


async def _wait_all(
    processes: list[asyncio.subprocess.Process], timeout: float
) -> list[int]:
    return await asyncio.wait_for(
        asyncio.gather(*(process.wait() for process in processes)), timeout=timeout
    )


def test_run_finishes_after_a_killed_node_and_its_group_restart(
    tmp_path: Path,
) -> None:
    binary = axl_binary()
    assert binary is not None
    # Short retries: the killed node's peers give up on it within seconds.
    transport = FIXTURE_TRANSPORT.model_copy(update={"retry_timeout_seconds": 1.0})
    draft = application_draft(
        compressed=True, participants=NODES, rounds=ROUNDS, transport=transport
    )
    (tmp_path / "plan.json").write_text(
        draft.model_dump_json(exclude={"algorithm_id"}, exclude_none=True)
    )

    async def run() -> tuple[list[int], list[int]]:
        async with local_axl_cluster(
            binary=binary, log_root=tmp_path / "axl", node_count=NODES
        ) as nodes:
            group = Group(tmp_path, nodes)
            processes = await group.start()
            try:
                deadline = time.monotonic() + 60
                while group.committed_round(VICTIM) < KILL_AFTER_ROUND:
                    assert time.monotonic() < deadline, group.logs(1)
                    assert processes[VICTIM].returncode is None, group.logs(1)
                    await asyncio.sleep(0.02)
                processes[VICTIM].kill()  # SIGKILL: no failure event, no RUN_FAILED
                stopped = await _wait_all(processes, timeout=120)

                processes = await group.start()
                resumed = await _wait_all(processes, timeout=120)
                assert resumed == [0] * NODES, group.logs(2)
                return stopped, resumed
            finally:
                for process in processes:
                    if process.returncode is None:
                        process.kill()
                await asyncio.gather(*(process.wait() for process in processes))

    stopped, _ = asyncio.run(run())

    assert stopped[VICTIM] == -9
    # The others noticed the missing node and stopped with "run failed".
    assert [code for rank, code in enumerate(stopped) if rank != VICTIM] == [5] * 3

    hashes = set[str]()
    for rank in range(NODES):
        archive = RunArchive.open(tmp_path / f"node-{rank}" / "run-store")
        hashes.add(archive.manifest_hash)
        assert archive.state.terminal is not None
        assert archive.state.terminal.result == "complete"
        assert archive.state.committed_round == ROUNDS - 1
        assert archive.state.incarnation == 1
        assert archive.algorithm_state is not None
        state = archive.algorithm_state.load_tensors()
        assert int(state["noloco.completed_outer_steps"][0]) == ROUNDS

        events = _events(tmp_path / f"node-{rank}")
        resumed = [event for event in events if event["event"] == "run_resumed"]
        assert len(resumed) == 1
        complete = [event for event in events if event["event"] == "node_complete"]
        assert [event["committed_rounds"] for event in complete] == [ROUNDS]
        # Each round was trained at most twice: the resume loses at most one.
        trained = [
            event["round_id"] for event in events if event["event"] == "round_metrics"
        ]
        redone = len(trained) - len(set(trained))
        assert redone <= 1, trained
    assert len(hashes) == 1
