"""Records of a node's lifecycle in its event log.

A node logs when it starts, forms or resumes its group, becomes ready and
completes. `dromeus watch` and `Node.run(..., on_progress=...)` read these
records back through `telemetry.progress`, which validates each one against the
model below, so the writer and every reader share one definition per record.
`node_id` is always the logging node's own AXL key.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from dromeus.manifests.models import PublicKey, RoundId, RunId, Sha256

Role: TypeAlias = Literal["initiator", "participant"]
# A node's restart count within one run: 0 for the first start, +1 per resume.
Incarnation: TypeAlias = Annotated[int, Field(ge=0)]


class _LifecycleRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: RunId


class NodeStartRecord(_LifecycleRecord):
    """The node checked its plan; it has not contacted AXL yet."""

    event: Literal["node_start"] = "node_start"
    role: Role
    num_rounds: int = Field(ge=1)
    pytorch_build: str  # plans pin the PyTorch release, not the build


class FormationStartedRecord(_LifecycleRecord):
    event: Literal["formation_started"] = "formation_started"
    node_id: PublicKey
    role: Role


class FormationCompletedRecord(_LifecycleRecord):
    event: Literal["formation_completed"] = "formation_completed"
    node_id: PublicKey
    manifest_hash: Sha256


class FormationFailedRecord(_LifecycleRecord):
    event: Literal["formation_failed"] = "formation_failed"
    error: str = Field(min_length=1)


class ResumeStartedRecord(_LifecycleRecord):
    """The node restarted to resume its run and waits for every member."""

    event: Literal["resume_started"] = "resume_started"
    node_id: PublicKey
    manifest_hash: Sha256
    incarnation: Incarnation


class RunResumedRecord(_LifecycleRecord):
    """Every member restarted; training continues from `round_id`."""

    event: Literal["run_resumed"] = "run_resumed"
    node_id: PublicKey
    manifest_hash: Sha256
    incarnation: Incarnation
    round_id: RoundId
    prepared_round: RoundId | None = None
    prepared_kept: bool


class NodeReadyRecord(_LifecycleRecord):
    """The group formed (or re-formed) and agreed on the sealed manifest."""

    event: Literal["node_ready"] = "node_ready"
    node_id: PublicKey
    manifest_hash: Sha256


class NodeCompleteRecord(_LifecycleRecord):
    event: Literal["node_complete"] = "node_complete"
    node_id: PublicKey
    manifest_hash: Sha256
    committed_rounds: int = Field(ge=1)


LifecycleRecord: TypeAlias = (
    NodeStartRecord
    | FormationStartedRecord
    | FormationCompletedRecord
    | FormationFailedRecord
    | ResumeStartedRecord
    | RunResumedRecord
    | NodeReadyRecord
    | NodeCompleteRecord
)

__all__ = [
    "FormationCompletedRecord",
    "FormationFailedRecord",
    "FormationStartedRecord",
    "LifecycleRecord",
    "NodeCompleteRecord",
    "NodeReadyRecord",
    "NodeStartRecord",
    "ResumeStartedRecord",
    "Role",
    "RunResumedRecord",
]
