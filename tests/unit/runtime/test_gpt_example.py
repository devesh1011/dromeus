"""The Gutenberg GPT example: text handling, records, model, metrics and plan."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

import dromeus
from examples import gpt_pooled_baseline as baseline
from examples import gpt_training as gpt

RECORD = gpt.BLOCK_SIZE + 1


def _gutenberg(body: bytes) -> bytes:
    return (
        b"The Project Gutenberg eBook of X\r\n\r\n"
        b"*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n"
        + body.replace(b"\n", b"\r\n")
        + b"\r\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nlicence\r\n"
    )


def test_book_text_drops_the_licence_and_crlf() -> None:
    assert gpt.book_text(_gutenberg(b"\nIt is a truth.\nUniversally.\n")) == (
        b"It is a truth.\nUniversally.\n"
    )
    with pytest.raises(ValueError):
        gpt.book_text(b"no markers")


def test_holdout_passage_has_a_fixed_size() -> None:
    body = bytes(range(97, 123)) * 2000
    passage = gpt.holdout_text(_gutenberg(body))
    assert len(passage) == gpt.HOLDOUT_RECORDS * RECORD
    with pytest.raises(ValueError):
        gpt.holdout_text(_gutenberg(b"short"))


def test_records_are_whole_and_do_not_overlap() -> None:
    records = gpt.to_records(bytes(range(256)) * 3)
    assert records.shape == (2, RECORD)
    assert records[1, 0] == RECORD % 256


def test_no_book_is_both_trained_on_and_held_out() -> None:
    trained = [n for author in gpt.AUTHORS.values() for n in author.books]
    held_out = [author.holdout for author in gpt.AUTHORS.values()]
    assert len(set(trained)) == len(trained)
    assert not set(trained) & set(held_out)


def test_model_size_and_per_record_loss() -> None:
    model = gpt.build_model()
    assert 10e6 < sum(p.numel() for p in model.parameters()) < 12e6
    batch = (torch.randint(0, 256, (3, RECORD), dtype=torch.uint8).to(gpt.device()),)
    losses = gpt.next_byte_loss(model, batch)
    assert losses.shape == (3,)
    # An untrained model is close to uniform over 256 bytes.
    assert abs(float(losses.detach().mean()) - math.log(256)) < 0.5


def test_local_data_and_holdout_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "train.bin").write_bytes(b"x" * (RECORD * 5 + 7))
    records = len(gpt.AUTHORS) * gpt.HOLDOUT_RECORDS
    holdout = bytes(range(256)) * (records * RECORD // 256)
    (tmp_path / "holdout.bin").write_bytes(holdout)
    monkeypatch.setenv("DROMEUS_GPT_DATA", str(tmp_path))
    monkeypatch.setenv("DROMEUS_GPT_MICRO_BATCH", "4")
    monkeypatch.setattr(gpt, "HOLDOUT_SHA256", hashlib.sha256(holdout).hexdigest())
    monkeypatch.setattr(gpt, "_holdout", None)

    task, data = gpt.setup()
    assert len(data.dataset) == 5  # pyright: ignore[reportArgumentType]
    assert data.micro_batch_size == 4
    metrics = task.compute_metrics(task.model_init())  # pyright: ignore[reportOptionalCall]
    per_author = {f"bits_per_byte_{a}" for a in gpt.AUTHORS}
    assert set(metrics) == {"bits_per_byte"} | per_author
    assert all(math.isfinite(v) and 6 < v < 10 for v in metrics.values())


def test_a_changed_holdout_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "holdout.bin").write_bytes(b"y" * RECORD)
    monkeypatch.setenv("DROMEUS_GPT_DATA", str(tmp_path))
    monkeypatch.setattr(gpt, "_holdout", None)
    with pytest.raises(ValueError, match="shared holdout"):
        gpt.evaluate(gpt.build_model())


def test_the_task_makes_a_plan(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yaml"
    dromeus.make_plan(
        gpt.task(),
        plan,
        run_id="gpt-test",
        num_nodes=8,
        num_rounds=2,
        steps_per_round=1,
    )
    dromeus.check_plan(plan, gpt.task())


def test_pooled_baseline_scores_once_per_group_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "train.bin").write_bytes(bytes(range(256)) * (RECORD * 3 // 256 + 1))
    records = len(gpt.AUTHORS) * gpt.HOLDOUT_RECORDS
    holdout = bytes(range(256)) * (records * RECORD // 256)
    (tmp_path / "holdout.bin").write_bytes(holdout)
    monkeypatch.setenv("DROMEUS_GPT_DATA", str(tmp_path))  # restored after the test
    monkeypatch.setattr(gpt, "HOLDOUT_SHA256", hashlib.sha256(holdout).hexdigest())
    monkeypatch.setattr(gpt, "_holdout", None)
    output = tmp_path / "baseline.jsonl"

    final = baseline.train(
        tmp_path, nodes=2, rounds=2, steps_per_round=1, output=output
    )

    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert [(line["round"], line["steps"]) for line in lines] == [(0, 2), (1, 4)]
    assert lines[-1]["records_seen"] == 4 * gpt.BATCH_SIZE
    assert {k: lines[-1][k] for k in final} == final
    assert set(final) == {"bits_per_byte"} | {f"bits_per_byte_{a}" for a in gpt.AUTHORS}
