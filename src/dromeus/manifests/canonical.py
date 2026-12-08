"""Canonical JSON encoding, hashing, and draft YAML parsing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from uuid import uuid4

import numpy as np
import yaml
from pydantic import BaseModel, ValidationError
from safetensors.numpy import (
    load_file as _load_file,  # pyright: ignore[reportUnknownVariableType]
)
from safetensors.numpy import (
    save_file as _save_file,  # pyright: ignore[reportUnknownVariableType]
)

from dromeus.errors import PlanError
from dromeus.manifests.models import (
    MANIFEST_VERSION,
    DraftRunSpec,
    OpaqueUpdateBundleMetadata,
    SealedManifest,
    SealedManifestExpectation,
    Tensor,
    TensorSchema,
)

_LoadSafetensors = Callable[[str], dict[str, np.ndarray]]
_SaveSafetensors = Callable[[dict[str, np.ndarray], str], None]
load_safetensors = cast(_LoadSafetensors, _load_file)
save_safetensors = cast(_SaveSafetensors, _save_file)


def canonical_json_bytes(value: object) -> bytes:
    """Encode a JSON-compatible value as deterministic, strict UTF-8 JSON."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def canonical_json(model: BaseModel) -> bytes:
    """Encode a validated model as deterministic UTF-8 JSON."""
    return canonical_json_bytes(model.model_dump(mode="json", exclude_none=True))


def canonical_hash(model: BaseModel) -> str:
    return hashlib.sha256(canonical_json(model)).hexdigest()


def validate_sealed_draft(
    manifest: SealedManifest,
    *,
    expected_draft_hash: str | None = None,
) -> None:
    """Verify the actual shared fields, not just the manifest's claimed hash."""
    draft = DraftRunSpec.model_validate(
        manifest.model_dump(mode="python", include=set(DraftRunSpec.model_fields))
    )
    actual = canonical_hash(draft)
    if actual != manifest.draft_hash:
        raise PlanError("sealed manifest plan fields do not match its plan hash")
    if expected_draft_hash is not None and actual != expected_draft_hash:
        raise PlanError("the group formed with a different plan from this node's plan")


def update_bundle_digest(metadata: OpaqueUpdateBundleMetadata) -> str:
    """Hash bundle identity and canonically ordered artifact descriptors."""
    ordered = tuple(sorted(metadata.artifacts, key=lambda artifact: artifact.name))
    return canonical_hash(metadata.model_copy(update={"artifacts": ordered}))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class EncodedBundleMetadata:
    path: Path
    tensor_schema: TensorSchema


def materialize_bundle_metadata(
    metadata: OpaqueUpdateBundleMetadata, root: Path
) -> EncodedBundleMetadata:
    """Atomically encode bundle metadata into a safetensors carrier artifact."""
    root.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(metadata)
    values = np.frombuffer(payload, dtype=np.uint8).view(np.int8).copy()
    identifier = uuid4().hex
    temp = root / f".{identifier}.tmp"
    final = root / f"{identifier}.safetensors"
    try:
        save_safetensors({"metadata": values}, str(temp))
        temp.replace(final)
    except BaseException:
        temp.unlink(missing_ok=True)
        final.unlink(missing_ok=True)
        raise
    return EncodedBundleMetadata(
        path=final,
        tensor_schema=TensorSchema(
            tensors=(Tensor(name="metadata", dtype="int8", shape=values.shape),)
        ),
    )


def parse_bundle_metadata(path: Path) -> OpaqueUpdateBundleMetadata:
    """Decode and validate current bundle metadata from its carrier artifact."""
    values = load_safetensors(str(path))
    if set(values) != {"metadata"} or values["metadata"].dtype != np.dtype(np.int8):
        raise PlanError("invalid update bundle metadata artifact")
    payload = np.ascontiguousarray(values["metadata"]).view(np.uint8).tobytes()
    return OpaqueUpdateBundleMetadata.model_validate_json(payload)


def parse_draft_yaml(source: str | bytes | Path) -> DraftRunSpec:
    """Parse and validate a plan from YAML text or a file path.

    Raises `PlanError` for malformed YAML, a plan written in another release's
    format, or invalid plan fields.
    """
    text = source.read_text() if isinstance(source, Path) else source
    where = f"invalid plan {source}" if isinstance(source, Path) else "invalid plan"
    try:
        values = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise PlanError(f"{where}: {error}") from error
    version = (
        cast(dict[str, object], values).get("manifest_version")
        if isinstance(values, dict)
        else None
    )
    if isinstance(version, int) and version != MANIFEST_VERSION:
        # Its field errors would only list the format's differences.
        raise PlanError(
            f"{where}: plan format {version} is from another Dromeus release; "
            f"this release reads format {MANIFEST_VERSION}. Write the plan again "
            "with this release."
        )
    try:
        return DraftRunSpec.model_validate(values)
    except ValidationError as error:
        raise PlanError(f"{where}: {_field_errors(error)}") from error


def _field_errors(error: ValidationError) -> str:
    """One `field: problem` entry per error, without echoing the input."""
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or 'plan'}: {item['msg']}"
        for item in error.errors(include_url=False, include_input=False)
    )


def parse_sealed_json(data: str | bytes) -> SealedManifest:
    return SealedManifest.model_validate_json(data)


def validate_sealed_expectation(
    expectation: SealedManifestExpectation,
    manifest: SealedManifest,
) -> None:
    """Reject a formed manifest that differs from machine-local preflight input."""
    if manifest.draft_hash != expectation.draft_hash:
        raise PlanError("sealed manifest plan does not match expectation")
    if manifest.participants != expectation.participants:
        raise PlanError("sealed manifest membership does not match expectation")
    if manifest.initial_checkpoint_hash != expectation.initial_checkpoint_hash:
        raise PlanError("sealed manifest checkpoint does not match expectation")
    if canonical_hash(manifest.tensor_schema) != expectation.tensor_schema_hash:
        raise PlanError("sealed manifest tensor schema does not match expectation")
