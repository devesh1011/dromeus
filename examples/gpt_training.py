"""A small byte-level GPT trained on Project Gutenberg books, one author per node.

Every node trains the same model on a different author's books; the text stays
on the node. Every node also scores the shared model on a public holdout: a
passage from one book per author that no node trains on. A node's
`bits_per_byte_<author>` falls for authors it never read only through the group.

Each node fetches its author's books once (any machine with internet access):

    python -m examples.gpt_training fetch austen data

`data/train.bin` holds the author's text and `data/holdout.bin` the shared
holdout, checked against `HOLDOUT_SHA256`. `fetch all data` pools every author's
books, for a single-machine baseline. Write the shared plan once:

    dromeus plan plan.yaml --task examples.gpt_training:task --run-id gpt-demo \\
        --num-nodes 8 --num-rounds 200 --steps-per-round 50

Then run every node:

    DROMEUS_GPT_DATA=data dromeus run --config node.yaml \\
        --task examples.gpt_training:setup

The model trains on CUDA when available, else Apple's MPS, else the CPU. Set
`DROMEUS_GPT_MICRO_BATCH` below `BATCH_SIZE` to use less memory per step; the
training batch, and so the result, stays the same.

The model follows Andrej Karpathy's MIT-licensed nanoGPT (pre-norm blocks,
causal self-attention, GELU MLP), sized down, without weight tying, with bytes
as tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

import dromeus

BLOCK_SIZE = 256  # bytes of context; a record is BLOCK_SIZE + 1 bytes
N_LAYER, N_HEAD, N_EMBD = 6, 6, 384
VOCAB_SIZE = 256  # one token per byte of UTF-8 text
BATCH_SIZE = 16
LEARNING_RATE = 6e-4
HOLDOUT_RECORDS = 32  # per author
HOLDOUT_SKIP_BYTES = 16 * 1024  # past each holdout book's title page and contents


@dataclass(frozen=True)
class Author:
    books: tuple[int, ...]  # Gutenberg ebook numbers this author's node trains on
    holdout: int  # a further book; a passage of it is the public holdout


AUTHORS = {
    "austen": Author((1342, 161, 158, 141, 121), 105),
    "dickens": Author((98, 1400, 730, 766, 46, 786), 963),
    "shakespeare": Author(
        (1524, 1533, 1513, 1531, 1532, 1514, 1522, 1519, 1526, 1515), 1540
    ),
    "twain": Author((76, 74, 86, 3176, 245, 119), 1837),
    "doyle": Author((1661, 244, 2097, 2852, 834, 108, 3289), 139),
    "melville": Author((2701, 1900, 4045, 21816, 10712), 11231),
    "brontes": Author((1260, 768, 767, 969, 9182), 1028),
    "wilde": Author((174, 844, 902, 790, 885, 773, 921, 887), 854),
}
HOLDOUT_SHA256 = "01aa0ef75fbab8da358c560e4f40de8a2198e5cd183d5d38fc60fcf48031f596"


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(N_EMBD)
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.attn_proj = nn.Linear(N_EMBD, N_EMBD)
        self.ln_2 = nn.LayerNorm(N_EMBD)
        self.fc = nn.Linear(N_EMBD, 4 * N_EMBD)
        self.mlp_proj = nn.Linear(4 * N_EMBD, N_EMBD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = (
            t.view(batch, length, N_HEAD, width // N_HEAD).transpose(1, 2)
            for t in self.qkv(self.ln_1(x)).split(N_EMBD, dim=2)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attn_proj(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp_proj(F.gelu(self.fc(self.ln_2(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token = nn.Embedding(VOCAB_SIZE, N_EMBD)
        self.position = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, VOCAB_SIZE, bias=False)
        for name, parameter in self.named_parameters():
            if name.endswith("bias"):
                nn.init.zeros_(parameter)
            elif parameter.ndim == 2:
                # GPT-2 init: residual projections scaled by depth.
                std = (
                    0.02 / math.sqrt(2 * N_LAYER)
                    if name.endswith("proj.weight")
                    else 0.02
                )
                nn.init.normal_(parameter, mean=0.0, std=std)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token(tokens) + self.position(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def build_model() -> nn.Module:
    return GPT().to(device())


def next_byte_loss(model: nn.Module, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Mean next-byte cross-entropy (nats) of each record, shape [B]."""
    (records,) = batch
    records = records.long()
    logits = model(records[:, :-1])
    losses = F.cross_entropy(logits.transpose(1, 2), records[:, 1:], reduction="none")
    return losses.mean(dim=1)


def data_dir() -> Path:
    return Path(os.environ.get("DROMEUS_GPT_DATA", "data"))


_holdout: torch.Tensor | None = None


def _holdout_records() -> torch.Tensor:
    """The public holdout, [authors * HOLDOUT_RECORDS, BLOCK_SIZE + 1] uint8."""
    global _holdout
    if _holdout is None:
        raw = (data_dir() / "holdout.bin").read_bytes()
        if hashlib.sha256(raw).hexdigest() != HOLDOUT_SHA256:
            raise ValueError(
                "holdout.bin differs from the shared holdout; fetch it again"
            )
        _holdout = torch.as_tensor(to_records(raw).copy())
    return _holdout


def evaluate(model: nn.Module) -> dict[str, float]:
    """Bits per byte on the public holdout: overall and per author."""
    records = _holdout_records().to(next(model.parameters()).device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        losses = torch.cat(
            [
                next_byte_loss(model, (records[start : start + BATCH_SIZE],))
                for start in range(0, len(records), BATCH_SIZE)
            ]
        )
    model.train(was_training)
    bits = (losses / math.log(2)).view(len(AUTHORS), HOLDOUT_RECORDS).mean(dim=1)
    metrics = {
        f"bits_per_byte_{name}": float(b) for name, b in zip(AUTHORS, bits, strict=True)
    }
    metrics["bits_per_byte"] = float(bits.mean())
    return metrics


def task() -> dromeus.TrainingTask:
    """The task every node builds identically."""
    return dromeus.TrainingTask(
        model_init=build_model,
        example_batch=(torch.zeros(2, BLOCK_SIZE + 1, dtype=torch.uint8),),
        per_example_loss=next_byte_loss,
        optimizer=dromeus.Optimizer.adamw(
            learning_rate=LEARNING_RATE, weight_decay=0.1
        ),
        batch_size=BATCH_SIZE,
        compute_metrics=evaluate,
        description=(
            f"Byte-level GPT ({N_LAYER} layers, {N_HEAD} heads, width {N_EMBD}, "
            f"context {BLOCK_SIZE}): next-byte cross-entropy on Project Gutenberg text"
        ),
    )


def to_records(text: bytes) -> np.ndarray:
    """Cut text into whole, non-overlapping records of BLOCK_SIZE + 1 bytes."""
    count = len(text) // (BLOCK_SIZE + 1)
    return np.frombuffer(text, dtype=np.uint8, count=count * (BLOCK_SIZE + 1)).reshape(
        count, BLOCK_SIZE + 1
    )


def local_data(directory: Path) -> dromeus.LocalData:
    """This node's own records; they never leave the machine."""
    raw = (directory / "train.bin").read_bytes()
    records = to_records(raw)
    if not len(records):
        raise ValueError(f"{directory / 'train.bin'} holds no whole record")
    micro_batch = int(os.environ.get("DROMEUS_GPT_MICRO_BATCH", BATCH_SIZE))
    return dromeus.LocalData(
        dataset=TensorDataset(torch.as_tensor(records.copy())),
        dataset_id=hashlib.sha256(raw).hexdigest(),
        micro_batch_size=micro_batch,
    )


def setup() -> tuple[dromeus.TrainingTask, dromeus.LocalData]:
    """Entry point for `dromeus run --task`."""
    return task(), local_data(data_dir())


# Fetching the books.


def book_text(raw: bytes) -> bytes:
    """A Gutenberg plain-text file's body: no licence header or footer, LF endings."""
    text = raw.replace(b"\r\n", b"\n")
    start = text.find(b"*** START OF")
    end = text.find(b"*** END OF")
    if start < 0 or end < start:
        raise ValueError("not a Project Gutenberg plain-text file")
    return text[text.index(b"\n", start) + 1 : end].strip() + b"\n"


def holdout_text(raw: bytes) -> bytes:
    """One author's holdout passage: HOLDOUT_RECORDS records from its book."""
    size = HOLDOUT_RECORDS * (BLOCK_SIZE + 1)
    passage = book_text(raw)[HOLDOUT_SKIP_BYTES : HOLDOUT_SKIP_BYTES + size]
    if len(passage) != size:
        raise ValueError("holdout book is too short")
    return passage


def download(number: int, cache: Path) -> bytes:
    path = cache / f"pg{number}.txt"
    if not path.is_file():
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        request = urllib.request.Request(url, headers={"User-Agent": "dromeus-example"})
        with urllib.request.urlopen(request, timeout=60) as answer:
            path.write_bytes(answer.read())
        time.sleep(1)  # be gentle with gutenberg.org
    return path.read_bytes()


def fetch(author: str, directory: Path) -> None:
    cache = directory / "books"
    cache.mkdir(parents=True, exist_ok=True)
    names = list(AUTHORS) if author == "all" else [author]
    train = b"".join(
        book_text(download(n, cache)) for name in names for n in AUTHORS[name].books
    )
    holdout = b"".join(
        holdout_text(download(a.holdout, cache)) for a in AUTHORS.values()
    )
    if hashlib.sha256(holdout).hexdigest() != HOLDOUT_SHA256:
        raise SystemExit(
            "the holdout books changed on gutenberg.org since HOLDOUT_SHA256 was "
            f"pinned (now {hashlib.sha256(holdout).hexdigest()})"
        )
    (directory / "train.bin").write_bytes(train)
    (directory / "holdout.bin").write_bytes(holdout)
    print(f"{author}: {len(to_records(train))} records, {len(train) / 1e6:.1f} MB")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch Project Gutenberg books")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("fetch", help="write train.bin and holdout.bin")
    command.add_argument("author", choices=[*AUTHORS, "all"])
    command.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    fetch(args.author, args.directory)


if __name__ == "__main__":
    main(sys.argv[1:])
