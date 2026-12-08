from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest
from support.sample_manifest import manifest_data, sealed_for

from dromeus import node as node_module
from dromeus.application import installed_versions
from dromeus.errors import ConfigError
from dromeus.manifests.models import DraftRunSpec, SealedManifest
from dromeus.membership.formation import FormationResult, create_invitation
from dromeus.node import NodeRole, load_node_config
from dromeus.runtime import ParticipantFormation, TrainingConfig
from dromeus.telemetry.events import JsonlEventSink
from dromeus.training.state import InitialCheckpoint
from dromeus.training.task import TrainingTask
from dromeus.transport.axl import AXLTransport
from dromeus.transport.interface import TransportError


def test_load_node_config_validates_frozen_initiator_inputs(tmp_path: Path) -> None:
    config_path = tmp_path / "node.yaml"
    config_path.write_text(
        "\n".join(
            (
                "role: initiator",
                f"plan_path: {tmp_path / 'draft.yaml'}",
                "axl_bridge_url: http://127.0.0.1:9002",
                f"output_dir: {tmp_path / 'run'}",
                f"invitation_path: {tmp_path / 'invitation.json'}",
            )
        ),
        encoding="utf-8",
    )

    config = load_node_config(config_path)

    assert config.role is NodeRole.INITIATOR
    assert config.axl_bridge_url == "http://127.0.0.1:9002"
    assert config.output_dir == tmp_path / "run"

    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "\nextra: rejected\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="extra"):
        load_node_config(config_path)


def test_load_node_config_rejects_non_loopback_axl_bridge(tmp_path: Path) -> None:
    config_path = tmp_path / "node.yaml"
    config_path.write_text(
        "\n".join(
            (
                "role: participant",
                f"plan_path: {tmp_path / 'draft.yaml'}",
                "axl_bridge_url: http://worker.example:9002",
                f"output_dir: {tmp_path / 'run'}",
                f"invitation_path: {tmp_path / 'invitation.json'}",
            )
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="loopback"):
        load_node_config(config_path)


def test_run_node_uses_deep_runtime_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    draft_data = manifest.model_dump(mode="python")
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del draft_data[field]
    # run_node refuses drafts made for another Dromeus or PyTorch version.
    dromeus_version, pytorch_version = installed_versions()
    draft_data["environment"] = {
        **draft_data["environment"],
        "dromeus_version": dromeus_version,
        "pytorch_version": pytorch_version,
    }
    draft = DraftRunSpec.model_validate(draft_data)
    plan_path = tmp_path / "draft.yaml"
    plan_path.write_text(draft.model_dump_json(), encoding="utf-8")
    invitation_path = tmp_path / "invitation.json"
    invitation = create_invitation(
        draft=draft,
        initiator_public_key="peer-0",
    )
    invitation_path.write_text(invitation.model_dump_json(), encoding="utf-8")
    captured: dict[str, object] = {}

    class FakeTransport:
        def __init__(self, config: object) -> None:
            captured["transport_config"] = config

        async def local_public_key(self) -> str:
            return "peer-1"

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            captured["runtime_init"] = kwargs
            self.event_sink = kwargs["event_sink"]

        async def run_to_completion(self, **kwargs: object) -> None:
            captured["lifecycle"] = kwargs

    base_training = cast(TrainingConfig, object())
    decorated_training = cast(TrainingConfig, object())

    class FakePreparedTraining:
        tensor_schema = None

        def validate_draft(self, draft: DraftRunSpec) -> None:
            assert draft.run_id == manifest.run_id

        def create_initial_checkpoint(self, path: Path) -> InitialCheckpoint:
            raise AssertionError("participant does not create initial checkpoint")

        def build_config(self, **kwargs: object) -> TrainingConfig:
            captured["training_build"] = kwargs
            return base_training

    def fake_prepare_training(actual: DraftRunSpec) -> FakePreparedTraining:
        captured["training_prepare"] = actual
        return FakePreparedTraining()

    def decorate_training(
        result: FormationResult,
        local_public_key: str,
        training: TrainingConfig,
    ) -> TrainingConfig:
        captured["training_decorator"] = {
            "result": result,
            "local_public_key": local_public_key,
            "training": training,
        }
        return decorated_training

    monkeypatch.setattr(node_module, "AXLTransport", FakeTransport)
    monkeypatch.setattr(node_module, "NodeRuntime", FakeRuntime)
    config = node_module.NodeConfig(
        role=NodeRole.PARTICIPANT,
        plan_path=plan_path,
        axl_bridge_url="http://127.0.0.1:9002",
        output_dir=tmp_path / "run",
        invitation_path=invitation_path,
    )

    asyncio.run(
        node_module.run_node(
            config,
            training_decorator=decorate_training,
            prepare_training=fake_prepare_training,
        )
    )

    lifecycle = cast(dict[str, object], captured["lifecycle"])
    assert captured["training_prepare"] == draft
    assert isinstance(lifecycle["formation"], ParticipantFormation)
    assert set(lifecycle) == {
        "formation",
        "training_factory",
        "manifest_expectation",
        "ready_hook",
        "completion_hook",
    }
    training_factory = lifecycle["training_factory"]
    assert callable(training_factory)
    formation_result = FormationResult(
        manifest=manifest,
        manifest_hash="a" * 64,
        checkpoint_path=tmp_path / "checkpoint.safetensors",
    )
    assert training_factory(formation_result) is decorated_training
    decorator_call = cast(dict[str, object], captured["training_decorator"])
    assert decorator_call == {
        "result": formation_result,
        "local_public_key": "peer-1",
        "training": base_training,
    }


def test_enrollment_window_is_an_initiator_setting(tmp_path: Path) -> None:
    def config_text(role: str) -> str:
        return "\n".join(
            (
                f"role: {role}",
                f"plan_path: {tmp_path / 'draft.yaml'}",
                "axl_bridge_url: http://127.0.0.1:9002",
                f"output_dir: {tmp_path / 'run'}",
                f"invitation_path: {tmp_path / 'invitation.json'}",
                "join_window_seconds: 600",
            )
        )

    config_path = tmp_path / "node.yaml"
    config_path.write_text(config_text("initiator"), encoding="utf-8")
    assert load_node_config(config_path).join_window_seconds == 600

    config_path.write_text(config_text("participant"), encoding="utf-8")
    with pytest.raises(ConfigError, match="initiator only"):
        load_node_config(config_path)


def test_initiator_writes_and_enforces_its_enrollment_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime, timedelta

    from dromeus.manifests.models import Invitation
    from dromeus.runtime import InitiatorFormation

    manifest = SealedManifest.model_validate(manifest_data())
    draft_data = manifest.model_dump(mode="python")
    for field in ("draft_hash", "participants", "initial_checkpoint_hash", "tensor_schema"):
        del draft_data[field]
    dromeus_version, pytorch_version = installed_versions()
    draft_data["environment"] = {
        **draft_data["environment"],
        "dromeus_version": dromeus_version,
        "pytorch_version": pytorch_version,
    }
    plan_path = tmp_path / "draft.yaml"
    plan_path.write_text(
        DraftRunSpec.model_validate(draft_data).model_dump_json(), encoding="utf-8"
    )
    captured: dict[str, object] = {}

    class FakeTransport:
        def __init__(self, config: object) -> None:
            pass

        async def local_public_key(self) -> str:
            return "peer-0"

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            self.event_sink = kwargs["event_sink"]

        async def run_to_completion(self, **kwargs: object) -> None:
            captured["formation"] = kwargs["formation"]

    class FakePreparedTraining:
        tensor_schema = manifest.tensor_schema

        def validate_draft(self, draft: DraftRunSpec) -> None:
            pass

        def create_initial_checkpoint(self, path: Path) -> InitialCheckpoint:
            return InitialCheckpoint(
                path=path, tensor_schema=manifest.tensor_schema, sha256="0" * 64
            )

        def build_config(self, **kwargs: object) -> TrainingConfig:
            raise AssertionError("formation is faked; training is never built")

    monkeypatch.setattr(node_module, "AXLTransport", FakeTransport)
    monkeypatch.setattr(node_module, "NodeRuntime", FakeRuntime)
    config = node_module.NodeConfig(
        role=NodeRole.INITIATOR,
        plan_path=plan_path,
        axl_bridge_url="http://127.0.0.1:9002",
        output_dir=tmp_path / "run",
        invitation_path=tmp_path / "invitation.json",
        join_window_seconds=600,
    )
    before = datetime.now(UTC)

    asyncio.run(
        node_module.run_node(
            config, prepare_training=lambda draft: FakePreparedTraining()
        )
    )

    invitation = Invitation.model_validate_json(
        (tmp_path / "invitation.json").read_bytes()
    )
    formation = captured["formation"]
    assert isinstance(formation, InitiatorFormation)
    assert invitation.enrollment_expires_at == formation.enrollment_expires_at
    assert invitation.enrollment_expires_at is not None
    assert (
        before + timedelta(seconds=600)
        <= invitation.enrollment_expires_at
        <= datetime.now(UTC) + timedelta(seconds=600)
    )


def test_participant_waits_for_a_completely_copied_invitation(tmp_path: Path) -> None:
    """Copying the invitation (scp, cp) creates the file before its bytes arrive."""
    from support.sample_manifest import manifest_data

    from dromeus.manifests.canonical import canonical_json
    from dromeus.manifests.models import DraftRunSpec
    from dromeus.membership.formation import create_invitation
    from dromeus.node import _read_invitation  # pyright: ignore[reportPrivateUsage]

    values = manifest_data()
    for field in ("participants", "draft_hash", "initial_checkpoint_hash", "tensor_schema"):
        del values[field]
    invitation = create_invitation(
        draft=DraftRunSpec.model_validate(values),
        initiator_public_key="peer-0",
    )
    path = tmp_path / "invitation.json"
    path.write_bytes(b"")  # created, not yet written
    payload = canonical_json(invitation)

    async def deliver_later() -> None:
        await asyncio.sleep(0.3)
        path.write_bytes(payload[: len(payload) // 2])  # partly written
        await asyncio.sleep(0.3)
        path.write_bytes(payload)

    async def scenario() -> object:
        writer = asyncio.create_task(deliver_later())
        received = await _read_invitation(path, timeout_seconds=5)
        await writer
        return received

    assert asyncio.run(scenario()) == invitation


def test_unreadable_invitation_times_out_as_formation_error(tmp_path: Path) -> None:
    from dromeus.errors import FormationError
    from dromeus.node import _read_invitation  # pyright: ignore[reportPrivateUsage]

    path = tmp_path / "invitation.json"
    path.write_text("{not json")

    with pytest.raises(FormationError, match="invitation"):
        asyncio.run(_read_invitation(path, timeout_seconds=0.5))


def test_failed_topology_snapshot_is_logged_and_does_not_fail_the_node(
    tmp_path: Path,
) -> None:
    # A completed run once failed here: the end-of-run snapshot is evidence only.
    class UnreachableBridge:
        async def topology(self) -> dict[str, object]:
            raise TransportError("failed to query AXL topology")

    sink = JsonlEventSink(tmp_path / "events.jsonl")
    snapshot = tmp_path / "topology-complete.json"

    asyncio.run(
        node_module._write_topology_snapshot(  # pyright: ignore[reportPrivateUsage]
            cast(AXLTransport, UnreachableBridge()),
            snapshot,
            sink=sink,
            run_id="run-1",
        )
    )

    assert not snapshot.exists()
    records = [json.loads(line) for line in sink.path.read_text().splitlines()]
    assert [record["event"] for record in records] == ["topology_snapshot_failed"]
    assert records[0]["run_id"] == "run-1"
    assert records[0]["snapshot"] == "topology-complete.json"
    assert records[0]["error"] == "failed to query AXL topology"


def _installed_plan(tmp_path: Path) -> DraftRunSpec:
    """Write a plan for the installed Dromeus and PyTorch and return it."""
    draft_data = SealedManifest.model_validate(manifest_data()).model_dump(
        mode="python"
    )
    for field in (
        "draft_hash",
        "participants",
        "initial_checkpoint_hash",
        "tensor_schema",
    ):
        del draft_data[field]
    dromeus_version, pytorch_version = installed_versions()
    draft_data["environment"] = {
        **draft_data["environment"],
        "dromeus_version": dromeus_version,
        "pytorch_version": pytorch_version,
    }
    draft = DraftRunSpec.model_validate(draft_data)
    (tmp_path / "draft.yaml").write_text(draft.model_dump_json(), encoding="utf-8")
    return draft


def _participant_config(tmp_path: Path) -> node_module.NodeConfig:
    return node_module.NodeConfig(
        role=NodeRole.PARTICIPANT,
        plan_path=tmp_path / "draft.yaml",
        axl_bridge_url="http://127.0.0.1:9002",
        output_dir=tmp_path / "run",
        invitation_path=tmp_path / "never-delivered.json",
        invitation_timeout_seconds=42,
    )


def test_node_resumes_the_unfinished_run_in_its_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dromeus.application import LocalData
    from dromeus.node import Node
    from dromeus.persistence.run_store import RunStore
    from dromeus.runtime import NodeRunResult, ResumeFormation
    from dromeus.telemetry.events import event_log_path

    draft = _installed_plan(tmp_path)
    manifest = sealed_for(draft)
    store = RunStore(tmp_path / "run" / "run-store")
    store.initialize(manifest)
    store.record_terminal("failed", {"error": "peer failed"})
    captured: dict[str, object] = {}

    class FakeTransport:
        def __init__(self, config: object) -> None:
            pass

        async def local_public_key(self) -> str:
            return "peer-1"

        async def topology(self) -> dict[str, object]:
            return {}

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            self.event_sink = kwargs["event_sink"]

        async def run_to_completion(self, **kwargs: object) -> NodeRunResult:
            captured["formation"] = kwargs["formation"]
            # A resumed node commits only the rounds left after its restart.
            result = NodeRunResult(
                formation=FormationResult(
                    manifest=manifest,
                    manifest_hash="a" * 64,
                    checkpoint_path=tmp_path / "initial.safetensors",
                ),
                commits=(),
            )
            hook = cast(
                Callable[[NodeRunResult], Awaitable[None]], kwargs["completion_hook"]
            )
            await hook(result)
            return result

    class FakePreparedTraining:
        tensor_schema = None

        def validate_draft(self, draft: DraftRunSpec) -> None:
            pass

    monkeypatch.setattr(node_module, "AXLTransport", FakeTransport)
    monkeypatch.setattr(node_module, "NodeRuntime", FakeRuntime)
    def prepare_task(**kwargs: object) -> FakePreparedTraining:
        return FakePreparedTraining()

    monkeypatch.setattr(node_module, "prepare_task", prepare_task)
    node = Node(_participant_config(tmp_path))

    result = asyncio.run(
        node.run(cast(TrainingTask, object()), data=cast(LocalData, object()))
    )

    assert captured["formation"] == ResumeFormation(timeout_seconds=42)
    assert result.committed_rounds == manifest.round_count
    records = [
        json.loads(line)
        for line in event_log_path(tmp_path / "run").read_text().splitlines()
    ]
    complete = [record for record in records if record["event"] == "node_complete"]
    assert [record["committed_rounds"] for record in complete] == [
        manifest.round_count
    ]


def test_node_run_hands_progress_to_on_progress_before_returning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dromeus.application import LocalData
    from dromeus.node import Node
    from dromeus.runtime import NodeRunResult
    from dromeus.telemetry.progress import NodeStarted, Progress, RunCompleted

    draft = _installed_plan(tmp_path)
    manifest = sealed_for(draft)
    invitation = create_invitation(draft=draft, initiator_public_key="peer-0")
    config = _participant_config(tmp_path)
    config.invitation_path.write_text(invitation.model_dump_json(), encoding="utf-8")

    class FakeTransport:
        def __init__(self, config: object) -> None:
            pass

        async def local_public_key(self) -> str:
            return "peer-1"

        async def topology(self) -> dict[str, object]:
            return {}

    class FakeRuntime:
        def __init__(self, **kwargs: object) -> None:
            self.event_sink = kwargs["event_sink"]

        async def run_to_completion(self, **kwargs: object) -> NodeRunResult:
            result = NodeRunResult(
                formation=FormationResult(
                    manifest=manifest,
                    manifest_hash="a" * 64,
                    checkpoint_path=tmp_path / "initial.safetensors",
                ),
                commits=(),
            )
            hook = cast(
                Callable[[NodeRunResult], Awaitable[None]], kwargs["completion_hook"]
            )
            await hook(result)
            return result

    class FakePreparedTraining:
        tensor_schema = None

        def validate_draft(self, draft: DraftRunSpec) -> None:
            pass

    def prepare_task(**kwargs: object) -> FakePreparedTraining:
        return FakePreparedTraining()

    monkeypatch.setattr(node_module, "AXLTransport", FakeTransport)
    monkeypatch.setattr(node_module, "NodeRuntime", FakeRuntime)
    monkeypatch.setattr(node_module, "prepare_task", prepare_task)
    seen: list[Progress] = []

    asyncio.run(
        Node(config).run(
            cast(TrainingTask, object()),
            data=cast(LocalData, object()),
            on_progress=seen.append,
        )
    )

    assert seen == [
        NodeStarted(
            run_id=draft.run_id, role="participant", num_rounds=draft.round_count
        ),
        RunCompleted(committed_rounds=manifest.round_count),
    ]


@pytest.mark.parametrize(
    ("stored", "message"),
    [("complete", "already complete"), ("other plan", "different plan")],
)
def test_node_refuses_a_run_it_cannot_resume_before_contacting_axl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str, message: str
) -> None:
    from dromeus.persistence.run_store import RunStore
    from dromeus.runtime import PreparedTraining

    draft = _installed_plan(tmp_path)
    store = RunStore(tmp_path / "run" / "run-store")
    if stored == "other plan":
        store.initialize(sealed_for(draft.model_copy(update={"run_id": "other"})))
    else:
        store.initialize(sealed_for(draft))
        store.record_terminal("complete")

    class UnreachableTransport:
        def __init__(self, config: object) -> None:
            raise AssertionError("AXL contacted for a run that cannot resume")

    def prepare_training(draft: DraftRunSpec) -> PreparedTraining:
        raise AssertionError("training prepared for a run that cannot resume")

    monkeypatch.setattr(node_module, "AXLTransport", UnreachableTransport)

    with pytest.raises(ConfigError, match=message):
        asyncio.run(
            node_module.run_node(
                _participant_config(tmp_path), prepare_training=prepare_training
            )
        )
