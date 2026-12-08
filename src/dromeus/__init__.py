"""Decentralized federated learning over Gensyn AXL.

Every node trains the same `TrainingTask` on its own records and exchanges NoLoCo
updates with one peer per round. Typical use:

1. Define a `TrainingTask` that every node builds identically.
2. One person writes the shared plan with `make_plan(task, "plan.yaml", ...)`.
3. Each node runs `await Node.from_file("node.yaml").run(task, data=LocalData(...))`,
   optionally with `on_progress=` to receive each `RoundCommitted` and other
   progress events as they happen.

Only the names exported here are the public, stable API.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import version as _version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dromeus.application import (
        LocalData,
        NoLoCo,
        Privacy,
        check_plan,
        code_hash,
        make_plan,
    )
    from dromeus.errors import (
        ConfigError,
        DromeusError,
        FormationError,
        PlanError,
        PrivacyError,
        RunError,
        TaskError,
    )
    from dromeus.manifests.models import DivergencePolicy, TransportLimits
    from dromeus.node import Node, RunResult
    from dromeus.persistence.privacy_ledger import PrivacyLedger
    from dromeus.telemetry.progress import (
        ConsensusMeasured,
        NodeReady,
        NodeStarted,
        Progress,
        ResumeStarted,
        RoundCommitted,
        RunCompleted,
        RunFailed,
        RunResumed,
    )
    from dromeus.training.optimizer_factory import OptimizerRegistration
    from dromeus.training.task import Optimizer, TrainingTask

__version__ = _version("dromeus")

# Imported on first use, so `import dromeus` stays light (no PyTorch until needed).
_EXPORTS = {
    "LocalData": "dromeus.application",
    "NoLoCo": "dromeus.application",
    "Privacy": "dromeus.application",
    "check_plan": "dromeus.application",
    "code_hash": "dromeus.application",
    "make_plan": "dromeus.application",
    "ConfigError": "dromeus.errors",
    "PlanError": "dromeus.errors",
    "DromeusError": "dromeus.errors",
    "FormationError": "dromeus.errors",
    "PrivacyError": "dromeus.errors",
    "RunError": "dromeus.errors",
    "TaskError": "dromeus.errors",
    "DivergencePolicy": "dromeus.manifests.models",
    "TransportLimits": "dromeus.manifests.models",
    "Node": "dromeus.node",
    "RunResult": "dromeus.node",
    "PrivacyLedger": "dromeus.persistence.privacy_ledger",
    "ConsensusMeasured": "dromeus.telemetry.progress",
    "NodeReady": "dromeus.telemetry.progress",
    "NodeStarted": "dromeus.telemetry.progress",
    "Progress": "dromeus.telemetry.progress",
    "ResumeStarted": "dromeus.telemetry.progress",
    "RoundCommitted": "dromeus.telemetry.progress",
    "RunCompleted": "dromeus.telemetry.progress",
    "RunFailed": "dromeus.telemetry.progress",
    "RunResumed": "dromeus.telemetry.progress",
    "OptimizerRegistration": "dromeus.training.optimizer_factory",
    "Optimizer": "dromeus.training.task",
    "TrainingTask": "dromeus.training.task",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'dromeus' has no attribute {name!r}")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "ConfigError",
    "ConsensusMeasured",
    "DivergencePolicy",
    "DromeusError",
    "FormationError",
    "LocalData",
    "Node",
    "NodeReady",
    "NodeStarted",
    "NoLoCo",
    "Optimizer",
    "OptimizerRegistration",
    "PlanError",
    "Privacy",
    "PrivacyError",
    "PrivacyLedger",
    "Progress",
    "ResumeStarted",
    "RoundCommitted",
    "RunCompleted",
    "RunError",
    "RunFailed",
    "RunResult",
    "RunResumed",
    "TaskError",
    "TrainingTask",
    "TransportLimits",
    "__version__",
    "check_plan",
    "code_hash",
    "make_plan",
]
