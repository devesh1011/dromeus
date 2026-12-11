"""The `dromeus` command: a thin shell over the library.

Each command parses its arguments, makes one library call and prints the
result. Errors print as one line and map to a stable exit code (`ExitCode`);
`--debug` adds the traceback.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import signal
import sys
import traceback
from collections.abc import Callable, Coroutine, Sequence
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Never, TextIO, TypeVar, cast

from dromeus.errors import (
    ConfigError,
    FormationError,
    PlanError,
    PrivacyError,
    RunError,
    TaskError,
    one_line,
)

if TYPE_CHECKING:
    from tqdm import tqdm

    from dromeus.application import LocalData
    from dromeus.telemetry.progress import Progress
    from dromeus.training.task import TrainingTask

_T = TypeVar("_T")


class ExitCode(IntEnum):
    """Process exit status of every `dromeus` command."""

    OK = 0
    ERROR = 1
    """Unexpected failure: a bug, or an exception from the task's own code."""
    USAGE = 2
    """The command line is malformed."""
    INVALID_INPUT = 3
    """A node config, plan, task or privacy setting is wrong."""
    FORMATION_FAILED = 4
    """The group did not form: invitation, enrollment or readiness failed."""
    RUN_FAILED = 5
    """The run failed after formation."""
    NOT_READY = 6
    """`dromeus doctor` found at least one failing check."""
    INTERRUPTED = 130
    """Stopped with Ctrl-C."""
    TERMINATED = 143
    """Stopped with SIGTERM, as `kill PID` sends."""


class Terminated(Exception):
    """`dromeus run` received SIGTERM and stopped the node cleanly."""


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    command = cast(Callable[[argparse.Namespace], ExitCode], args.command)
    debug = bool(getattr(args, "debug", False))
    try:
        return int(command(args))
    except KeyboardInterrupt:
        _print_error("interrupted")
        return ExitCode.INTERRUPTED
    except Terminated:
        _print_error("terminated")
        return ExitCode.TERMINATED
    except Exception as error:
        if debug:
            traceback.print_exc()
        code = exit_code_for(error)
        message = one_line(str(error)) or type(error).__name__
        if code is ExitCode.ERROR:
            message = f"unexpected {type(error).__name__}: {message}"
            if not debug:
                message += " (rerun with --debug for the traceback)"
        _print_error(message)
        return code


def exit_code_for(error: BaseException) -> ExitCode:
    """Map a failure to its documented exit code."""
    if isinstance(error, FormationError):
        return ExitCode.FORMATION_FAILED
    if isinstance(error, RunError):
        return ExitCode.RUN_FAILED
    if isinstance(error, ConfigError | PlanError | TaskError | PrivacyError):
        return ExitCode.INVALID_INPUT
    return ExitCode.ERROR


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS,  # so `dromeus --debug run` and `run --debug` agree
        help="print full tracebacks on errors",
    )
    parser = argparse.ArgumentParser(
        prog="dromeus",
        description="Decentralized federated learning over Gensyn AXL.",
        parents=[common],
    )
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(title="commands", required=True)
    task_help = (
        "module:callable returning the TrainingTask, or (TrainingTask, LocalData); "
        "the module is imported from the current directory"
    )

    run = commands.add_parser(
        "run", parents=[common], help="join the group and train every round"
    )
    run.add_argument("--config", required=True, type=Path, help="node config YAML")
    run.add_argument(
        "--task",
        required=True,
        help="module:callable returning (TrainingTask, LocalData) for this node",
    )
    run.set_defaults(command=_run)

    check = commands.add_parser(
        "check",
        parents=[common],
        help="check a plan against the task and this machine, offline",
    )
    check.add_argument("--plan", required=True, type=Path, help="shared plan YAML")
    check.add_argument("--task", required=True, help=task_help)
    check.set_defaults(command=_check)

    plan = commands.add_parser(
        "plan",
        parents=[common],
        help="write the group's shared plan for a task",
        description=(
            "Write the shared plan with default NoLoCo, transport and no privacy. "
            "For privacy, transport or divergence settings call make_plan from "
            "Python."
        ),
    )
    plan.add_argument("output", type=Path, help="plan YAML to write")
    plan.add_argument("--task", required=True, help=task_help)
    plan.add_argument("--run-id", required=True)
    plan.add_argument(
        "--num-nodes", required=True, type=int, help="nodes in the group (4 to 16)"
    )
    plan.add_argument("--num-rounds", required=True, type=int)
    plan.add_argument(
        "--steps-per-round",
        required=True,
        type=int,
        help="training steps each node takes between exchanges",
    )
    plan.add_argument(
        "--axl-version",
        help="AXL build every node runs (default: the AXL bundled with Dromeus)",
    )
    plan.add_argument("--seed", type=int, default=0)
    plan.set_defaults(command=_plan)

    doctor = commands.add_parser(
        "doctor",
        parents=[common],
        help="check that this machine is ready to run a node",
    )
    doctor.add_argument("--config", required=True, type=Path, help="node config YAML")
    doctor.add_argument("--task", help=f"also check the plan against it; {task_help}")
    doctor.set_defaults(command=_doctor)

    watch = commands.add_parser(
        "watch",
        parents=[common],
        help="follow a node's rounds, loss and consensus distance",
    )
    watch.add_argument(
        "--output-dir", required=True, type=Path, help="output_dir from the node config"
    )
    watch.add_argument(
        "--once", action="store_true", help="print what is logged so far and exit"
    )
    watch.set_defaults(command=_watch)
    return parser


def _run(args: argparse.Namespace) -> ExitCode:
    from dromeus.node import Node, load_node_config

    config = load_node_config(cast(Path, args.config))
    task, data = load_task(cast(str, args.task))
    if data is None:
        raise ConfigError(
            f"{args.task} must return (TrainingTask, LocalData) to run a node"
        )
    display = ProgressDisplay()
    try:
        node_run = Node(config).run(task, data=data, on_progress=display.show)
        result = asyncio.run(_stop_on_sigterm(node_run))
    finally:
        display.close()
    print(
        f"run {result.run_id} complete: {result.committed_rounds} rounds committed, "
        f"manifest {result.manifest_hash}"
    )
    if result.events_dropped:
        print(
            f"dromeus: {result.events_dropped} event log record(s) were dropped "
            "because the log could not keep up; the log and watch miss them",
            file=sys.stderr,
        )
    return ExitCode.OK


async def _stop_on_sigterm(coroutine: Coroutine[object, object, _T]) -> _T:
    """Await `coroutine`; on SIGTERM cancel it, as Ctrl-C does, and raise `Terminated`.

    Without this SIGTERM ends the process at once: the node logs no `run_failed`
    record and `watch` can only say it stopped without logging a result.
    """
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    terminated = False

    def terminate() -> None:
        nonlocal terminated
        terminated = True
        task.cancel()

    try:
        loop.add_signal_handler(signal.SIGTERM, terminate)
    except (NotImplementedError, RuntimeError):  # Windows, or not the main thread
        return await coroutine
    try:
        return await coroutine
    except asyncio.CancelledError:
        if terminated:
            raise Terminated from None
        raise
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def _check(args: argparse.Namespace) -> ExitCode:
    from dromeus.application import check_plan, load_draft
    from dromeus.manifests.canonical import canonical_hash

    path = cast(Path, args.plan)
    task, _ = load_task(cast(str, args.task))
    check_plan(path, task)
    draft = load_draft(path)
    print(f"plan {path} matches this task and machine")
    print("  task fingerprint (model, loss, code, batch, optimizer): match")
    print(
        f"  Dromeus {draft.environment.dromeus_version}, "
        f"PyTorch {draft.environment.pytorch_version}: installed"
    )
    print(f"  plan hash: {canonical_hash(draft)}")
    return ExitCode.OK


def _plan(args: argparse.Namespace) -> ExitCode:
    from dromeus.application import make_plan

    task, _ = load_task(cast(str, args.task))
    path = cast(Path, args.output)
    digest = make_plan(
        task,
        path,
        run_id=cast(str, args.run_id),
        num_nodes=cast(int, args.num_nodes),
        num_rounds=cast(int, args.num_rounds),
        steps_per_round=cast(int, args.steps_per_round),
        axl_version=cast(str | None, args.axl_version),
        seed=cast(int, args.seed),
    )
    print(f"wrote {path}; plan hash {digest}")
    return ExitCode.OK


def _doctor(args: argparse.Namespace) -> ExitCode:
    from dromeus.diagnostics import Status, diagnose

    reference = cast(str | None, args.task)
    task = None if reference is None else load_task(reference)[0]
    findings = asyncio.run(diagnose(cast(Path, args.config), task=task))
    width = max(len(finding.check) for finding in findings)
    for finding in findings:
        print(f"{finding.status.value:<5} {finding.check:<{width}}  {finding.detail}")
        if finding.fix is not None:
            print(f"{'':<5} {'':<{width}}  fix: {finding.fix}")
    if any(finding.status is Status.FAIL for finding in findings):
        return ExitCode.NOT_READY
    return ExitCode.OK


def _watch(args: argparse.Namespace) -> ExitCode:
    from dromeus.telemetry.events import event_log_path
    from dromeus.telemetry.liveness import node_is_running
    from dromeus.telemetry.progress import NodeStarted, RunFailed, read_progress

    output_dir = cast(Path, args.output_dir)
    code = ExitCode.OK
    display = ProgressDisplay()
    try:
        for item in read_progress(
            event_log_path(output_dir),
            follow=not args.once,
            is_running=lambda: node_is_running(output_dir),
        ):
            display.show(item)
            if isinstance(item, RunFailed):
                code = ExitCode.RUN_FAILED
            elif isinstance(item, NodeStarted):
                code = ExitCode.OK  # restarted after a failure, to resume
    finally:
        display.close()
    return code


def _has_width(stream: TextIO) -> bool:
    try:
        return os.get_terminal_size(stream.fileno()).columns > 0
    except (OSError, ValueError):  # no file descriptor: let tqdm pick a width
        return True


class ProgressDisplay:
    """Shows a node's progress items, as `run` and `watch` print them.

    On a terminal, committed rounds move one progress bar, with the latest loss
    and consensus distance beside it, and every other item prints as a line
    above it. Otherwise (output redirected to a file, or a terminal reporting
    no width, where a bar would draw nothing) each item prints as one line.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = sys.stdout if stream is None else stream
        self._as_bar = self._stream.isatty() and _has_width(self._stream)
        self._bar: tqdm[Never] | None = None
        self._total: int | None = None
        self._postfix: dict[str, str] = {}

    def show(self, item: Progress) -> None:
        from dromeus.telemetry.progress import (
            ConsensusMeasured,
            NodeStarted,
            RoundCommitted,
            RunCompleted,
            RunFailed,
            RunResumed,
        )

        if not self._as_bar:
            print(describe_progress(item), file=self._stream, flush=True)
            return
        match item:
            case RoundCommitted():
                bar = self._open_bar(initial=item.round_id)
                if item.local_loss is not None:
                    self._postfix["loss"] = f"{item.local_loss:.4g}"
                bar.set_postfix_str(self._postfix_text(), refresh=False)
                bar.update(item.round_id + 1 - bar.n)
            case ConsensusMeasured():
                bar = self._open_bar(initial=item.round_id + 1)
                self._postfix["distance"] = f"{item.normalized_rms:.3g}"
                bar.set_postfix_str(self._postfix_text())
            case NodeStarted():
                self.close()
                self._total = item.num_rounds
                self._write(describe_progress(item))
            case RunCompleted() | RunFailed():
                self.close()
                self._write(describe_progress(item))
            case RunResumed():
                self.close()
                self._write(describe_progress(item))
                self._open_bar(initial=item.round_id)
            case _:
                self._write(describe_progress(item))

    def close(self) -> None:
        """Finish the bar, if one is showing; lines printed later go below it."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None
            self._postfix = {}

    def _write(self, line: str) -> None:
        from tqdm import tqdm

        tqdm.write(line, file=self._stream)

    def _open_bar(self, *, initial: int) -> tqdm[Never]:
        from tqdm import tqdm

        bar = self._bar
        if bar is None:
            bar = self._bar = tqdm(
                total=self._total,
                initial=initial,
                desc="training",
                unit="round",
                file=self._stream,
                dynamic_ncols=True,
            )
        return bar

    def _postfix_text(self) -> str:
        return ", ".join(f"{name}={value}" for name, value in self._postfix.items())


def describe_progress(item: Progress) -> str:
    """One terminal line for one progress item."""
    from dromeus.telemetry.progress import (
        ConsensusMeasured,
        NodeReady,
        NodeStarted,
        ResumeStarted,
        RoundCommitted,
        RunCompleted,
        RunResumed,
    )

    match item:
        case NodeStarted():
            return f"node started: run {item.run_id} as {item.role}"
        case NodeReady():
            return f"group formed: manifest {item.manifest_hash[:16]}"
        case ResumeStarted():
            return (
                f"resuming run {item.run_id} (restart {item.incarnation}): "
                "waiting for every member to restart"
            )
        case RunResumed():
            return f"group resumed: continuing from round {item.round_id}"
        case RoundCommitted():
            loss = "-" if item.local_loss is None else f"{item.local_loss:.4g}"
            metrics = "".join(
                f"  {name} {value:.4g}" for name, value in sorted(item.metrics.items())
            )
            peer = "sat out" if item.peer_id is None else f"peer {item.peer_id[:8]}"
            return (
                f"round {item.round_id:>5}  loss {loss}{metrics}  "
                f"{item.round_seconds:.1f}s  {peer}"
            )
        case ConsensusMeasured():
            return (
                f"round {item.round_id:>5}  consensus distance "
                f"{item.normalized_rms:.4g}"
            )
        case RunCompleted():
            return f"run complete: {item.committed_rounds} rounds committed"
        case _:
            where = "" if item.round_id is None else f" in round {item.round_id}"
            return f"run failed{where}: {item.error}"


def load_task(reference: str) -> tuple[TrainingTask, LocalData | None]:
    """Call a `module:callable` that returns a task, or a task and local data.

    The current directory is importable, as with `python -m`.
    """
    from dromeus.application import LocalData
    from dromeus.training.task import TrainingTask

    module_name, separator, name = reference.partition(":")
    if not separator or not module_name or not name:
        raise ConfigError(f"task must be given as module:callable, got {reference!r}")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name is not None and module_name.startswith(error.name):
            raise ConfigError(
                f"cannot import {module_name!r} from {os.getcwd()}: {error}"
            ) from error
        raise
    setup = getattr(module, name, None)
    if not callable(setup):
        raise ConfigError(f"{reference} is not a callable in {module_name}")
    value: object = setup()
    if isinstance(value, TrainingTask):
        return value, None
    match value:
        case (TrainingTask() as task, LocalData() as local):
            return task, local
        case _:
            raise ConfigError(
                f"{reference} must return a TrainingTask or "
                f"(TrainingTask, LocalData), not {type(value).__name__}"
            )


def _print_error(message: str) -> None:
    print(f"dromeus: {message}", file=sys.stderr, flush=True)


def _version() -> str:
    from importlib.metadata import version

    return f"dromeus {version('dromeus')}"
