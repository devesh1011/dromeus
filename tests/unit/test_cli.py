"""The `dromeus` command: arguments, output and exit codes."""

from __future__ import annotations

import asyncio
import io
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel
from support.paths import REPO_ROOT

from dromeus import cli
from dromeus.node import Node, RunResult
from dromeus.cli import (
    ExitCode,
    ProgressDisplay,
    describe_progress,
    exit_code_for,
    load_task,
    main,
)
from dromeus.errors import (
    ConfigError,
    PlanError,
    DromeusError,
    FormationError,
    PrivacyError,
    RunError,
    TaskError,
)
from dromeus.telemetry.events import JsonlEventSink, append_record, event_log_path
from dromeus.telemetry.evidence import (
    ConsensusObservationEvidence,
    RoundMetricsEvidence,
    RunFailedEvidence,
)
from dromeus.telemetry.lifecycle import (
    NodeCompleteRecord,
    NodeReadyRecord,
    NodeStartRecord,
    ResumeStartedRecord,
    RunResumedRecord,
)
from dromeus.telemetry.progress import (
    ConsensusMeasured,
    NodeReady,
    NodeStarted,
    RoundCommitted,
    RunCompleted,
    RunFailed,
    RunResumed,
)

EXAMPLE_TASK = "examples.custom_training:task"


@pytest.fixture
def in_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task references resolve from the current directory, as for users."""
    monkeypatch.chdir(REPO_ROOT)


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ConfigError("x"), ExitCode.INVALID_INPUT),
        (PlanError("x"), ExitCode.INVALID_INPUT),
        (TaskError("x"), ExitCode.INVALID_INPUT),
        (PrivacyError("x"), ExitCode.INVALID_INPUT),
        (FormationError("x"), ExitCode.FORMATION_FAILED),
        (RunError("x"), ExitCode.RUN_FAILED),
        (DromeusError("x"), ExitCode.ERROR),
        (KeyError("x"), ExitCode.ERROR),
    ],
)
def test_errors_map_to_stable_exit_codes(error: Exception, code: ExitCode) -> None:
    assert exit_code_for(error) is code


def test_exit_code_values_are_stable() -> None:
    assert {code.name: code.value for code in ExitCode} == {
        "OK": 0,
        "ERROR": 1,
        "USAGE": 2,
        "INVALID_INPUT": 3,
        "FORMATION_FAILED": 4,
        "RUN_FAILED": 5,
        "NOT_READY": 6,
        "INTERRUPTED": 130,
        "TERMINATED": 143,
    }


def _node_config(tmp_path: Path, **overrides: object) -> Path:
    values: dict[str, object] = {
        "role": "initiator",
        "plan_path": str(tmp_path / "draft.yaml"),
        "axl_bridge_url": "http://127.0.0.1:9002",
        "output_dir": str(tmp_path / "run"),
        "invitation_path": str(tmp_path / "invitation.json"),
    }
    values.update(overrides)
    path = tmp_path / "node.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def test_input_errors_print_one_line_without_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _node_config(tmp_path, extra="rejected")

    code = main(["run", "--config", str(config), "--task", EXAMPLE_TASK])

    err = capsys.readouterr().err
    assert code == ExitCode.INVALID_INPUT
    assert err.startswith("dromeus: invalid node config")
    assert err.count("\n") == 1
    assert "Traceback" not in err


@pytest.mark.parametrize("dropped", [0, 3])
def test_run_says_when_log_records_were_dropped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    dropped: int,
) -> None:
    async def finished(
        self: Node, task: object, *, data: object, on_progress: object = None
    ) -> RunResult:
        return RunResult(
            run_id="r",
            manifest_hash="a" * 64,
            committed_rounds=2,
            events_dropped=dropped,
        )

    def loaded(reference: str) -> tuple[object, object]:
        return object(), object()

    monkeypatch.setattr(cli, "load_task", loaded)
    monkeypatch.setattr(Node, "run", finished)

    code = main(["run", "--config", str(_node_config(tmp_path)), "--task", "x:y"])

    output = capsys.readouterr()
    assert code == ExitCode.OK
    assert output.out.splitlines()[-1].startswith("run r complete: 2 rounds committed")
    assert ("3 event log record(s) were dropped" in output.err) == bool(dropped)


def test_run_stops_cleanly_on_sigterm(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped: list[bool] = []

    async def training(
        self: Node, task: object, *, data: object, on_progress: object = None
    ) -> RunResult:
        asyncio.get_running_loop().call_later(
            0.05, os.kill, os.getpid(), signal.SIGTERM
        )
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            stopped.append(True)  # the node's own shutdown runs, as on Ctrl-C
            raise
        raise AssertionError("SIGTERM did not stop the node")

    def loaded(reference: str) -> tuple[object, object]:
        return object(), object()

    monkeypatch.setattr(cli, "load_task", loaded)
    monkeypatch.setattr(Node, "run", training)

    code = main(["run", "--config", str(_node_config(tmp_path)), "--task", "x:y"])

    assert code == ExitCode.TERMINATED
    assert stopped == [True]
    assert capsys.readouterr().err == "dromeus: terminated\n"
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


@pytest.mark.parametrize("position", ["before", "after"])
def test_debug_adds_the_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], position: str
) -> None:
    config = _node_config(tmp_path, extra="rejected")
    command = ["run", "--config", str(config), "--task", EXAMPLE_TASK]
    argv = ["--debug", *command] if position == "before" else [*command, "--debug"]

    code = main(argv)

    assert code == ExitCode.INVALID_INPUT
    assert "Traceback" in capsys.readouterr().err


def test_unexpected_errors_name_their_type_and_point_at_debug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken(reference: str) -> object:
        raise KeyError("missing column")

    monkeypatch.setattr(cli, "load_task", broken)

    code = main(["check", "--plan", str(tmp_path / "d.yaml"), "--task", "m:f"])

    err = capsys.readouterr().err
    assert code == ExitCode.ERROR
    assert "unexpected KeyError" in err
    assert "--debug" in err


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("no_separator", "module:callable"),
        ("missing_module_xyz:setup", "cannot import"),
        ("examples.custom_training:MODEL_DEFINITION", "not a callable"),
        ("examples.custom_training:build_model", "must return a TrainingTask"),
    ],
)
def test_bad_task_references_are_input_errors(
    in_repo: None, reference: str, message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_task(reference)


def test_task_reference_may_return_task_or_task_and_data(
    in_repo: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from dromeus import LocalData, TrainingTask

    task, local = load_task(EXAMPLE_TASK)
    assert isinstance(task, TrainingTask)
    assert local is None

    data = tmp_path / "local.npz"
    np.savez(
        data,
        inputs=np.zeros((4, 3), dtype=np.float32),
        targets=np.zeros((4, 1), dtype=np.float32),
    )
    monkeypatch.setenv("DROMEUS_LOCAL_DATA", str(data))
    task, local = load_task("examples.custom_training:setup")
    assert isinstance(task, TrainingTask)
    assert isinstance(local, LocalData)


def test_run_requires_local_data(
    in_repo: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _node_config(tmp_path)

    code = main(["run", "--config", str(config), "--task", EXAMPLE_TASK])

    assert code == ExitCode.INVALID_INPUT
    assert "(TrainingTask, LocalData)" in capsys.readouterr().err


def test_draft_then_check_round_trip(
    in_repo: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from dromeus import application

    monkeypatch.setattr(application, "bundled_axl_version", lambda: "bundled-axl")
    draft = tmp_path / "draft.yaml"

    code = main(
        [
            "plan",
            str(draft),
            "--task",
            EXAMPLE_TASK,
            "--run-id",
            "cli-test",
            "--num-nodes",
            "4",
            "--num-rounds",
            "3",
            "--steps-per-round",
            "2",
        ]
    )
    assert code == ExitCode.OK
    drafted = capsys.readouterr().out
    values = yaml.safe_load(draft.read_text())
    assert values["run_id"] == "cli-test"
    assert values["environment"]["axl_version"] == "bundled-axl"

    code = main(["check", "--plan", str(draft), "--task", EXAMPLE_TASK])

    out = capsys.readouterr().out
    assert code == ExitCode.OK
    assert "matches this task and machine" in out
    digest = drafted.rsplit("plan hash ", 1)[1].strip()
    assert f"plan hash: {digest}" in out


def test_check_names_what_differs(
    in_repo: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    draft = tmp_path / "draft.yaml"
    from examples.custom_training import task

    from dromeus import make_plan

    make_plan(
        task(),
        draft,
        run_id="cli-test",
        num_nodes=4,
        num_rounds=3,
        steps_per_round=2,
        axl_version="test-axl",
    )
    values = yaml.safe_load(draft.read_text())
    values["training"]["loss_definition_hash"] = "0" * 64
    draft.write_text(yaml.safe_dump(values))

    code = main(["check", "--plan", str(draft), "--task", EXAMPLE_TASK])

    assert code == ExitCode.INVALID_INPUT
    assert "loss_definition_hash" in capsys.readouterr().err


MANIFEST = "a" * 64
NODE = "peer-0"


def _log(output_dir: Path, *records: BaseModel) -> None:
    sink = JsonlEventSink(event_log_path(output_dir))
    for record in records:
        assert append_record(sink, record)


def _start() -> NodeStartRecord:
    return NodeStartRecord(
        run_id="r", role="initiator", num_rounds=3, pytorch_build="2.13.0"
    )


def _round_record(
    round_id: int, *, peer_id: str | None, metrics: dict[str, float], seconds: float
) -> RoundMetricsEvidence:
    return RoundMetricsEvidence(
        run_id="r",
        manifest_hash=MANIFEST,
        node_id=NODE,
        message_id=f"metric-{round_id}",
        peer_id=peer_id,
        round_id=round_id,
        local_loss=0.25,
        evaluation_metrics=metrics,
        local_compute_seconds=1.0,
        peer_wait_seconds=seconds - 1.0,
        transfer_seconds=0.0,
        mixing_seconds=0.0,
        evaluation_seconds=0.0,
        retries=0,
    )


def _complete(committed_rounds: int) -> NodeCompleteRecord:
    return NodeCompleteRecord(
        run_id="r",
        node_id=NODE,
        manifest_hash=MANIFEST,
        committed_rounds=committed_rounds,
    )


def _write_log(output_dir: Path, *, fail: bool) -> None:
    _log(
        output_dir,
        _start(),
        NodeReadyRecord(run_id="r", node_id=NODE, manifest_hash=MANIFEST),
        _round_record(0, peer_id="b" * 64, metrics={"rmse": 0.5}, seconds=2.0),
        ConsensusObservationEvidence(
            run_id="r",
            manifest_hash=MANIFEST,
            node_id=NODE,
            message_id="consensus-0",
            round_id=0,
            normalized_rms=0.01,
            absolute_rms_spread=0.02,
            mean_sketch_norm=2.0,
            denominator_degenerate=False,
            sketch_count=4,
        ),
        RunFailedEvidence(
            run_id="r",
            manifest_hash=MANIFEST,
            node_id=NODE,
            message_id="run-failed-1",
            round_id=1,
            error_type="PeerRunFailureError",
            error="peer lost",
        )
        if fail
        else _complete(1),
    )


def test_watch_prints_rounds_and_completion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_log(tmp_path, fail=False)

    code = main(["watch", "--output-dir", str(tmp_path), "--once"])

    assert code == ExitCode.OK
    assert capsys.readouterr().out.splitlines() == [
        "node started: run r as initiator",
        f"group formed: manifest {'a' * 16}",
        f"round     0  loss 0.25  rmse 0.5  2.0s  peer {'b' * 8}",
        "round     0  consensus distance 0.01",
        "run complete: 1 rounds committed",
    ]


def test_watch_shows_a_round_the_node_sat_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _log(
        tmp_path, _round_record(4, peer_id=None, metrics={}, seconds=1.5), _complete(5)
    )

    assert main(["watch", "--output-dir", str(tmp_path), "--once"]) == ExitCode.OK
    assert capsys.readouterr().out.splitlines()[0] == (
        "round     4  loss 0.25  1.5s  sat out"
    )


def test_watch_exits_with_run_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_log(tmp_path, fail=True)

    code = main(["watch", "--output-dir", str(tmp_path), "--once"])

    assert code == ExitCode.RUN_FAILED
    assert capsys.readouterr().out.splitlines()[-1] == (
        "run failed in round 1: peer lost"
    )


def test_watch_follows_a_node_restarted_to_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_log(tmp_path, fail=True)
    _log(
        tmp_path,
        _start(),
        ResumeStartedRecord(
            run_id="r", node_id=NODE, manifest_hash=MANIFEST, incarnation=1
        ),
        RunResumedRecord(
            run_id="r",
            node_id=NODE,
            manifest_hash=MANIFEST,
            incarnation=1,
            round_id=1,
            prepared_kept=False,
        ),
    )

    code = main(["watch", "--output-dir", str(tmp_path), "--once"])

    assert code == ExitCode.OK
    assert capsys.readouterr().out.splitlines()[-4:] == [
        "run failed in round 1: peer lost",
        "node started: run r as initiator",
        "resuming run r (restart 1): waiting for every member to restart",
        "group resumed: continuing from round 1",
    ]


def test_watch_exits_when_the_node_stopped_without_a_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Found in the quickstart: a node that died without a terminal event left
    # `watch` waiting forever.
    _log(tmp_path, _start())

    code = main(["watch", "--output-dir", str(tmp_path)])

    assert code == ExitCode.RUN_FAILED
    assert capsys.readouterr().out.splitlines()[-1] == (
        "run failed: the node stopped without logging a result"
    )


def test_watch_without_a_log_is_an_input_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["watch", "--output-dir", str(tmp_path), "--once"])

    assert code == ExitCode.INVALID_INPUT
    assert "event log not found" in capsys.readouterr().err


def test_doctor_prints_each_finding_and_fails_when_one_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from dromeus import diagnostics
    from dromeus.diagnostics import Finding, Status

    async def fake_diagnose(config_path: Path, **kwargs: object) -> list[Finding]:
        return [
            Finding("config", Status.OK, "loaded"),
            Finding("peers", Status.FAIL, "0 peer links up", fix="check Peers"),
        ]

    monkeypatch.setattr(diagnostics, "diagnose", fake_diagnose)

    code = main(["doctor", "--config", str(tmp_path / "node.yaml")])

    assert code == ExitCode.NOT_READY
    assert capsys.readouterr().out.splitlines() == [
        "ok    config  loaded",
        "fail  peers   0 peer links up",
        "              fix: check Peers",
    ]


def test_python_dash_m_dromeus_runs_the_command() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "dromeus", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stdout.startswith("dromeus ")


def test_malformed_draft_is_an_input_error(
    in_repo: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Found on AWS: an unquoted all-zero hash reads as the integer 0."""
    draft = tmp_path / "draft.yaml"
    from examples.custom_training import task

    from dromeus import make_plan

    make_plan(
        task(),
        draft,
        run_id="cli-test",
        num_nodes=4,
        num_rounds=3,
        steps_per_round=2,
        axl_version="test-axl",
    )
    text = draft.read_text()
    start = text.index("  loss_definition_hash: ")
    end = text.index("\n", start)
    draft.write_text(text[:start] + "  loss_definition_hash: " + "0" * 64 + text[end:])

    code = main(["check", "--plan", str(draft), "--task", EXAMPLE_TASK])

    err = capsys.readouterr().err
    assert code == ExitCode.INVALID_INPUT
    assert f"invalid plan {draft}" in err
    assert "DraftRunSpec" not in err
    assert "loss_definition_hash" in err


def test_run_with_a_missing_draft_is_an_input_error(
    in_repo: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import numpy as np

    data = tmp_path / "local.npz"
    np.savez(
        data,
        inputs=np.zeros((4, 3), dtype=np.float32),
        targets=np.zeros((4, 1), dtype=np.float32),
    )
    monkeypatch.setenv("DROMEUS_LOCAL_DATA", str(data))
    config = _node_config(tmp_path)  # draft.yaml is never written

    code = main(
        ["run", "--config", str(config), "--task", "examples.custom_training:setup"]
    )

    assert code == ExitCode.INVALID_INPUT
    assert "cannot read plan" in capsys.readouterr().err


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _round(round_id: int, loss: float) -> RoundCommitted:
    return RoundCommitted(
        round_id=round_id,
        peer_id="b" * 64,
        local_loss=loss,
        metrics={},
        round_seconds=1.0,
        encoded_bytes=None,
    )


def test_progress_display_draws_one_bar_for_rounds_on_a_terminal() -> None:
    terminal = _Terminal()
    display = ProgressDisplay(terminal)
    for item in [
        NodeStarted(run_id="r", role="initiator", num_rounds=3),
        NodeReady(run_id="r", manifest_hash="a" * 64),
        _round(0, 0.5),
        ConsensusMeasured(round_id=0, normalized_rms=0.0123),
        _round(1, 0.25),
        _round(2, 0.125),
        RunCompleted(committed_rounds=3),
    ]:
        display.show(item)
    display.close()

    screen = terminal.getvalue().replace("\r", "\n")
    lines = [line.strip() for line in screen.splitlines() if line.strip()]
    assert lines[:2] == [
        "node started: run r as initiator",
        f"group formed: manifest {'a' * 16}",
    ]
    assert any("1/3" in line and "loss=0.5, distance=0.0123" in line for line in lines)
    assert any("3/3" in line and "loss=0.125" in line for line in lines)
    assert not any(line.startswith("round ") for line in lines)  # no per-round lines
    assert lines[-1] == "run complete: 3 rounds committed"


def test_progress_display_resumes_its_bar_from_the_resumed_round() -> None:
    terminal = _Terminal()
    display = ProgressDisplay(terminal)
    display.show(NodeStarted(run_id="r", role="participant", num_rounds=10))
    display.show(RunResumed(round_id=6))
    display.show(_round(6, 0.5))
    display.close()

    screen = terminal.getvalue().replace("\r", "\n")
    assert "group resumed: continuing from round 6" in screen
    assert "7/10" in screen


def test_progress_display_prints_lines_when_output_is_not_a_terminal() -> None:
    output = io.StringIO()
    display = ProgressDisplay(output)
    items = [
        NodeStarted(run_id="r", role="initiator", num_rounds=3),
        _round(0, 0.5),
        RunFailed(error="peer lost", round_id=1),
    ]
    for item in items:
        display.show(item)
    display.close()

    assert output.getvalue().splitlines() == [describe_progress(i) for i in items]


def test_progress_display_prints_lines_on_a_terminal_with_no_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A pseudo-terminal can report 0 columns; tqdm then draws nothing at all.
    class ZeroWidthTerminal(_Terminal):
        def fileno(self) -> int:
            return 99

    def no_width(fd: int) -> os.terminal_size:
        return os.terminal_size((0, 0))

    monkeypatch.setattr(cli.os, "get_terminal_size", no_width)
    output = ZeroWidthTerminal()
    display = ProgressDisplay(output)
    display.show(_round(0, 0.5))
    display.close()

    assert output.getvalue().splitlines() == [describe_progress(_round(0, 0.5))]
