"""Privacy policy identity is bound to the draft and sealed manifest."""

import pytest
from support.application_fixture import private_draft_values
from support.sample_manifest import manifest_data

from dromeus.manifests.canonical import canonical_hash, validate_sealed_draft
from dromeus.manifests.models import DraftRunSpec, PrivacyPolicy, SealedManifest


def test_private_policy_is_bound_to_draft_identity() -> None:
    value = private_draft_values()
    draft = DraftRunSpec.model_validate(value)
    privacy = value["privacy"]
    assert isinstance(privacy, PrivacyPolicy)
    changed = dict(value, privacy=privacy.model_copy(update={"noise_multiplier": 2}))
    assert canonical_hash(draft) != canonical_hash(DraftRunSpec.model_validate(changed))


def test_sealed_draft_rejects_changed_private_policy() -> None:
    values = private_draft_values()
    draft = DraftRunSpec.model_validate(values)
    original = manifest_data()
    values.update(
        {
            key: original[key]
            for key in ("participants", "initial_checkpoint_hash", "tensor_schema")
        }
    )
    values["draft_hash"] = canonical_hash(draft)
    sealed = SealedManifest.model_validate(values)
    validate_sealed_draft(sealed)
    assert sealed.privacy is not None
    tampered = sealed.model_copy(
        update={"privacy": sealed.privacy.model_copy(update={"noise_multiplier": 2})}
    )
    with pytest.raises(ValueError, match="sealed manifest plan fields"):
        validate_sealed_draft(tampered)
