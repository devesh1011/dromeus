"""Deterministic random pairings for fixed membership.

Each round pairs the members at random from the run seed. With an odd count, one
member sits out the round instead: it trains and applies its outer step alone.
Members take turns sitting out in a fixed order, so over any N consecutive rounds
of an N-member group each member sits out exactly once. Even groups never have a
member sitting out.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from dromeus.manifests.models import (
    MAX_PARTICIPANT_COUNT,
    Participant,
    ParticipantCountError,
    PublicKey,
    RoundId,
)


@dataclass(frozen=True, slots=True)
class Pairing:
    """One round's disjoint peer pairs."""

    round_id: RoundId
    pairs: tuple[tuple[PublicKey, PublicKey], ...]
    sitting_out: PublicKey | None = None

    @property
    def peers(self) -> tuple[PublicKey, ...]:
        return tuple(peer for pair in self.pairs for peer in pair)

    def peer_for(self, local_public_key: PublicKey) -> PublicKey | None:
        """This member's partner for the round, or None if it sits out."""
        if local_public_key == self.sitting_out:
            return None
        for left, right in self.pairs:
            if left == local_public_key:
                return right
            if right == local_public_key:
                return left
        raise KeyError(f"unknown peer: {local_public_key}")


class PeerScheduler:
    """Derive identical pairings from membership, seed, and round number."""

    def __init__(
        self,
        participants: Sequence[Participant | PublicKey],
        *,
        seed: int,
    ) -> None:
        self._members = self._normalise_members(participants)
        self._seed = seed
        # A seeded but round-independent order, so turns are fair and unbiased.
        self._sit_out_order = tuple(
            sorted(
                self._members,
                key=lambda key: (
                    hashlib.sha256(f"{seed}\x00sit-out\x00{key}".encode()).digest(),
                    key,
                ),
            )
        )

    def schedule(self, round_id: RoundId) -> Pairing:
        """Return the deterministic pairing for one round."""
        if round_id < 0:
            raise ValueError("round_id must be non-negative")
        members = self._members
        sitting_out: PublicKey | None = None
        if len(members) % 2:
            sitting_out = self._sit_out_order[round_id % len(members)]
            members = tuple(key for key in members if key != sitting_out)
        ordered = sorted(
            members,
            key=lambda key: (
                hashlib.sha256(
                    f"{self._seed}\x00{round_id}\x00{key}".encode()
                ).digest(),
                key,
            ),
        )
        pairs: list[tuple[PublicKey, PublicKey]] = []
        for index in range(0, len(ordered), 2):
            left, right = sorted((ordered[index], ordered[index + 1]))
            pairs.append((left, right))
        return Pairing(round_id=round_id, pairs=tuple(pairs), sitting_out=sitting_out)

    @staticmethod
    def _normalise_members(
        participants: Sequence[Participant | PublicKey],
    ) -> tuple[PublicKey, ...]:
        if not participants:
            raise ParticipantCountError(
                "scheduler participant count must be between 2 and 16 inclusive"
            )
        first = participants[0]
        if isinstance(first, Participant):
            if not all(
                isinstance(participant, Participant) for participant in participants
            ):
                raise ValueError(
                    "participants must all be Participant models or public keys"
                )
            models = cast(Sequence[Participant], participants)
            if len({participant.node_index for participant in models}) != len(models):
                raise ValueError("participant node indices must be unique")
            members: tuple[PublicKey, ...] = tuple(
                participant.public_key
                for participant in sorted(models, key=lambda item: item.node_index)
            )
        elif any(isinstance(participant, Participant) for participant in participants):
            raise ValueError(
                "participants must all be Participant models or public keys"
            )
        else:
            members = tuple(
                cast(PublicKey, participant) for participant in participants
            )
        if any(not member for member in members):
            raise ValueError("participant public keys must not be empty")
        if len(set(members)) != len(members):
            raise ValueError("participant public keys must be unique")
        count = len(members)
        # The pair scheduler also serves two-peer engine seams; manifests enforce
        # the production run-group minimum of four participants.
        if count < 2 or count > MAX_PARTICIPANT_COUNT:
            raise ParticipantCountError(
                "scheduler participant count must be between 2 and 16 inclusive"
            )
        return members


__all__ = ["Pairing", "ParticipantCountError", "PeerScheduler"]
