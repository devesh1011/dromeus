from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from support.run_store import persist_commit
from support.sample_manifest import manifest_data

from dromeus.manifests.models import SealedManifest
from dromeus.persistence import run_store as run_store_module
from dromeus.persistence.archive import ARCHIVE_VERSION, RunArchive
from dromeus.persistence.run_store import RunStore, RunStoreError


def test_run_store_persists_round_artifacts_and_terminal_result(tmp_path: Path) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    store = RunStore(tmp_path / "run")

    manifest_hash = store.initialize(manifest)
    state = persist_commit(
        store,
        committed_round=0,
        algorithm_state={"layer.weight": np.array([[2.0]], dtype=np.float32)},
        state_checksum="a" * 64,
        schedule={
            "round_id": 0,
            "peer": "peer-1",
            "nested": {"items": [1]},
        },
        metrics={"loss": 0.5},
        transfer_diagnostics={"retries": 1},
    )

    assert state.archive_version == ARCHIVE_VERSION
    assert state.manifest_hash == manifest_hash
    assert state.committed_round == 0
    archive = RunArchive.open(tmp_path / "run")
    assert archive.algorithm_state is not None
    loaded = archive.algorithm_state.load_tensors()
    assert np.array_equal(loaded["layer.weight"], np.array([[2.0]], dtype=np.float32))
    assert len(list((tmp_path / "run" / "checkpoints").glob("*.safetensors"))) == 1
    assert state.schedule_history[0]["nested"] == {"items": (1,)}
    archive.verify_checkpoint_integrity()
    assert not list((tmp_path / "run" / "checkpoints").glob("*.tmp"))

    store.record_terminal("complete", {"round": 0})
    store.record_terminal("complete", {"round": 0})
    terminal = store.load_state().terminal
    assert terminal is not None
    assert terminal.result == "complete"
    assert terminal.diagnostics == {"round": 0}
    with pytest.raises(RunStoreError, match="terminal result already recorded"):
        store.record_terminal("failed", {"round": 0})


def test_run_store_exposes_round_only_after_peer_confirmation(tmp_path: Path) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    store = RunStore(tmp_path / "run")
    store.initialize(manifest)

    prepared = store.persist_prepared_commit(
        committed_round=0,
        algorithm_state={"layer.weight": np.array([[2.0]], dtype=np.float32)},
        state_checksum="a" * 64,
        schedule={"round_id": 0, "peer": "peer-1"},
    )

    assert prepared.committed_round == -1
    assert prepared.algorithm_state is None
    assert prepared.prepared_commit is not None
    assert prepared.prepared_commit.round_id == 0
    confirmed = store.confirm_prepared_commit(
        committed_round=0,
        state_checksum="a" * 64,
    )
    assert confirmed.committed_round == 0
    assert confirmed.prepared_commit is None
    assert confirmed.algorithm_state is not None
    assert confirmed.algorithm_state.relative_path.endswith(
        "committed-round-000000.safetensors"
    )


def test_run_store_persists_consensus_result_once(tmp_path: Path) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    store = RunStore(tmp_path / "run")
    store.initialize(manifest)

    store.record_consensus(
        round_id=0,
        normalized_rms=0.125,
        sketch_count=4,
    )
    store.record_consensus(
        round_id=0,
        normalized_rms=0.125,
        sketch_count=4,
    )

    consensus = store.load_state().consensus
    assert len(consensus) == 1
    assert consensus[0].round_id == 0
    assert consensus[0].normalized_rms == 0.125
    assert consensus[0].sketch_count == 4
    with pytest.raises(RunStoreError, match="consensus result already recorded"):
        store.record_consensus(
            round_id=0,
            normalized_rms=0.25,
            sketch_count=4,
        )


def test_run_store_retains_only_latest_checkpoint_after_hundreds_of_rounds(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "run")
    store.initialize(SealedManifest.model_validate(manifest_data()))

    for round_id in range(300):
        persist_commit(
            store,
            committed_round=round_id,
            algorithm_state={
                "layer.weight": np.array([round_id], dtype=np.float32)
            },
            state_checksum=f"{round_id + 1:064x}",
            schedule={"round_id": round_id, "peer": "peer-1"},
        )

    checkpoints = list((tmp_path / "run" / "checkpoints").glob("*.safetensors"))
    assert len(checkpoints) == 1
    assert checkpoints[0].name == "committed-round-000299.safetensors"


def test_failed_preparation_removes_uncommitted_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = RunStore(tmp_path / "run")
    store.initialize(SealedManifest.model_validate(manifest_data()))

    def fail_write(*_args: object, **_kwargs: object) -> None:
        raise RunStoreError("injected state failure")

    monkeypatch.setattr(run_store_module, "_atomic_write_json", fail_write)
    with pytest.raises(RunStoreError, match="injected"):
        store.persist_prepared_commit(
            committed_round=0,
            algorithm_state={"layer.weight": np.array([1], dtype=np.float32)},
            state_checksum="a" * 64,
            schedule={"round_id": 0, "peer": "peer-1"},
        )

    assert not list((tmp_path / "run" / "checkpoints").glob("*.safetensors"))


def test_crash_during_replacement_preserves_valid_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "run"
    store = RunStore(root)
    store.initialize(SealedManifest.model_validate(manifest_data()))
    persist_commit(
        store,
        committed_round=0,
        algorithm_state={"layer.weight": np.array([1], dtype=np.float32)},
        state_checksum="a" * 64,
        schedule={"round_id": 0, "peer": "peer-1"},
    )
    store.persist_prepared_commit(
        committed_round=1,
        algorithm_state={"layer.weight": np.array([2], dtype=np.float32)},
        state_checksum="b" * 64,
        schedule={"round_id": 1, "peer": "peer-1"},
    )
    real_replace = run_store_module.os.replace

    def fail_state_replace(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
    ) -> None:
        if Path(destination) == root / "state.json":
            raise OSError("injected replacement crash")
        real_replace(source, destination)

    monkeypatch.setattr(run_store_module.os, "replace", fail_state_replace)
    with pytest.raises(RunStoreError, match="state.json"):
        store.confirm_prepared_commit(committed_round=1, state_checksum="b" * 64)

    archive = RunArchive.open(root)
    archive.verify_checkpoint_integrity()
    assert archive.state.committed_round == 0
    assert archive.prepared_commit is not None
    assert len(list((root / "checkpoints").glob("*.safetensors"))) == 2

    monkeypatch.setattr(run_store_module.os, "replace", real_replace)
    store.confirm_prepared_commit(committed_round=1, state_checksum="b" * 64)
    assert len(list((root / "checkpoints").glob("*.safetensors"))) == 1


def _store_with_prepared_round(root: Path) -> RunStore:
    """A run with round 0 confirmed and round 1 prepared, as at a crash."""
    store = RunStore(root)
    store.initialize(SealedManifest.model_validate(manifest_data()))
    persist_commit(
        store,
        committed_round=0,
        algorithm_state={"layer.weight": np.array([1], dtype=np.float32)},
        state_checksum="a" * 64,
        schedule={"round_id": 0, "peer": "peer-1"},
    )
    store.persist_prepared_commit(
        committed_round=1,
        algorithm_state={"layer.weight": np.array([2], dtype=np.float32)},
        state_checksum="b" * 64,
        schedule={"round_id": 1, "peer": "peer-1"},
    )
    return store


def test_terminal_failure_keeps_prepared_checkpoint_for_resume(tmp_path: Path) -> None:
    # The peer may already have confirmed round 1; only a resume can decide.
    root = tmp_path / "run"
    store = _store_with_prepared_round(root)

    store.record_terminal("failed", {"round": 1})

    state = store.load_state()
    assert state.committed_round == 0
    assert state.prepared_commit is not None
    assert state.prepared_commit.round_id == 1
    assert len(list((root / "checkpoints").glob("*.safetensors"))) == 2


def test_new_run_starts_at_incarnation_zero(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    assert not store.exists()

    store.initialize(SealedManifest.model_validate(manifest_data()))

    assert store.exists()
    assert store.load_state().incarnation == 0


def test_reopen_clears_failure_and_starts_a_new_incarnation(tmp_path: Path) -> None:
    store = _store_with_prepared_round(tmp_path / "run")
    store.record_terminal("failed", {"round": 1})

    first = store.reopen()
    second = store.reopen()

    assert first.terminal is None
    assert (first.incarnation, second.incarnation) == (1, 2)
    assert second.committed_round == 0
    assert second.prepared_commit is not None


def test_reopen_refuses_a_completed_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    store.initialize(SealedManifest.model_validate(manifest_data()))
    store.record_terminal("complete", {"committed_rounds": 0})

    with pytest.raises(RunStoreError, match="already complete"):
        store.reopen()


def test_settle_keeps_prepared_round_as_committed(tmp_path: Path) -> None:
    root = tmp_path / "run"
    store = _store_with_prepared_round(root)

    state = store.settle_prepared(keep=True)

    assert state.committed_round == 1
    assert state.state_checksum == "b" * 64
    assert state.prepared_commit is None
    assert len(list((root / "checkpoints").glob("*.safetensors"))) == 1


def test_settle_discards_prepared_round_to_redo_it(tmp_path: Path) -> None:
    root = tmp_path / "run"
    store = _store_with_prepared_round(root)

    state = store.settle_prepared(keep=False)

    assert state.committed_round == 0
    assert state.state_checksum == "a" * 64
    assert state.prepared_commit is None
    assert len(list((root / "checkpoints").glob("*.safetensors"))) == 1
    # The discarded round can be prepared again.
    store.persist_prepared_commit(
        committed_round=1,
        algorithm_state={"layer.weight": np.array([3], dtype=np.float32)},
        state_checksum="c" * 64,
        schedule={"round_id": 1, "peer": "peer-1"},
    )


def test_settle_without_prepared_round_changes_nothing(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    store.initialize(SealedManifest.model_validate(manifest_data()))

    assert store.settle_prepared(keep=True) == store.load_state()


def test_load_manifest_returns_the_sealed_manifest(tmp_path: Path) -> None:
    manifest = SealedManifest.model_validate(manifest_data())
    store = RunStore(tmp_path / "run")
    store.initialize(manifest)

    assert RunStore(tmp_path / "run").load_manifest() == manifest


def test_committed_tensors_are_the_last_confirmed_round(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "run")
    store.initialize(SealedManifest.model_validate(manifest_data()))
    assert store.load_committed_tensors() is None

    store = _store_with_prepared_round(tmp_path / "prepared")
    committed = store.load_committed_tensors()

    assert committed is not None
    np.testing.assert_array_equal(
        committed["layer.weight"], np.array([1], dtype=np.float32)
    )


def test_initial_checkpoint_is_kept_for_resume(tmp_path: Path) -> None:
    source = tmp_path / "initial.safetensors"
    source.write_bytes(b"initial weights")
    digest = run_store_module.file_sha256(source)
    store = RunStore(tmp_path / "run")

    store.retain_initial_checkpoint(source, digest)
    source.unlink()

    kept = store.initial_checkpoint(digest)
    assert kept.read_bytes() == b"initial weights"
    store.retain_initial_checkpoint(kept, digest)  # already kept: no change


def test_initial_checkpoint_must_match_the_manifest(tmp_path: Path) -> None:
    source = tmp_path / "initial.safetensors"
    source.write_bytes(b"initial weights")
    store = RunStore(tmp_path / "run")

    with pytest.raises(RunStoreError, match="does not match"):
        store.retain_initial_checkpoint(source, "f" * 64)
    with pytest.raises(RunStoreError, match="missing"):
        store.initial_checkpoint("f" * 64)
    assert not list((tmp_path / "run").glob("*initial*"))
