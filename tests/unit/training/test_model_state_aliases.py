"""Alias and overlap detection over a model's state, on every local device."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from dromeus.errors import TaskError
from dromeus.training.model_state import model_state_alias_groups

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


class _Holder(nn.Module):
    def __init__(self, **tensors: torch.Tensor) -> None:
        super().__init__()
        for name, value in tensors.items():
            self.register_buffer(name, value)


@pytest.mark.parametrize("device", DEVICES)
def test_separate_tensors_do_not_overlap(device: str) -> None:
    model = nn.Sequential(nn.Embedding(256, 384), nn.Embedding(256, 384)).to(device)
    assert model_state_alias_groups(model) == ()


@pytest.mark.parametrize("device", DEVICES)
def test_a_tie_is_an_alias_group(device: str) -> None:
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    model[1].weight = model[0].weight
    assert model_state_alias_groups(model.to(device)) == (("0.weight", "1.weight"),)


@pytest.mark.parametrize("device", DEVICES)
def test_partly_overlapping_views_are_refused(device: str) -> None:
    storage = torch.zeros(10, device=device)
    with pytest.raises(TaskError, match="overlapping"):
        model_state_alias_groups(_Holder(a=storage[:6], b=storage[4:]))


@pytest.mark.parametrize("device", DEVICES)
def test_disjoint_views_of_one_storage_are_allowed(device: str) -> None:
    storage = torch.zeros(10, device=device)
    assert model_state_alias_groups(_Holder(a=storage[:5], b=storage[5:])) == ()
