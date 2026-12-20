"""Safe model weight saving, loading and legacy migration."""

import os
import tempfile
import warnings
from collections.abc import Mapping

import torch


LEGACY_KEY_MAP = {
    "bfe": "se_hfr.bfe",
    "vis_mfe": "se_hfr.me_vis",
    "ir_mfe": "se_hfr.me_ir",
    "pafe": "se_hfr.me_shared",
    "mn_vis": "se_hfr.enhance_vis",
    "mn_ir": "se_hfr.enhance_ir",
    "vis_dgfp": "se_hfr.dre_vis",
    "ir_dgfp": "se_hfr.dre_ir",
    "mhcsab_vis": "sg_cfa.sgcmp.hcmab_vis",
    "mhcsab_ir": "sg_cfa.sgcmp.hcmab_ir",
    "fusion_block": "sa_aff",
}
_SAM_CONTAINERS = {"vis_mfe", "ir_mfe", "pafe", "fusion_block"}
_DECODERS = ("se_hfr.auxiliary_decoder.", "se_hfr.primary_decoder.")


def read_checkpoint(path):
    """Load on CPU using PyTorch's restricted loader, with no pickle fallback."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary")
    return checkpoint


def _validate_state(expected, supplied, context):
    if not isinstance(supplied, Mapping):
        raise ValueError(f"{context}: expected a state dictionary")
    missing = set(expected) - set(supplied)
    unexpected = set(supplied) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"{context}: missing keys {sorted(missing)}, "
            f"unexpected keys {sorted(unexpected)}"
        )
    for key, target in expected.items():
        value = supplied[key]
        if not isinstance(target, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise ValueError(f"{context}.{key}: expected tensor state")
        if target.shape != value.shape:
            raise ValueError(
                f"{context}.{key}: shape {tuple(value.shape)} "
                f"does not match {tuple(target.shape)}"
            )
        if target.layout != value.layout:
            raise ValueError(f"{context}.{key}: tensor layout mismatch")


def _prepare_model(model, checkpoint):
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary")
    if "format_version" in checkpoint or "model" in checkpoint:
        version = checkpoint.get("format_version")
        if type(version) is not int or version != 1:
            raise ValueError(f"Unsupported checkpoint format version: {version!r}")
        state = checkpoint.get("model")
        _validate_state(model.state_dict(), state, "model")
        return "sgfnet", state

    if set(checkpoint) != set(LEGACY_KEY_MAP):
        raise ValueError(
            "Legacy checkpoint module keys differ: "
            f"missing {sorted(set(LEGACY_KEY_MAP) - set(checkpoint))}, "
            f"unexpected {sorted(set(checkpoint) - set(LEGACY_KEY_MAP))}"
        )
    migrated = {}
    for old_name, new_name in LEGACY_KEY_MAP.items():
        source = checkpoint[old_name]
        if not isinstance(source, Mapping) or not all(isinstance(k, str) for k in source):
            raise ValueError(f"Legacy {old_name}: expected a string-keyed state dictionary")
        filtered = {
            key: value for key, value in source.items()
            if not (old_name in _SAM_CONTAINERS and key.startswith("sam_model."))
        }
        leaf = model.get_submodule(new_name)
        _validate_state(leaf.state_dict(), filtered, old_name)
        migrated.update((f"{new_name}.{key}", value) for key, value in filtered.items())

    expected = {
        key: value for key, value in model.state_dict().items()
        if not key.startswith(_DECODERS)
    }
    _validate_state(expected, migrated, "legacy model")
    return "legacy", migrated


def load_model_weights(model, checkpoint_dict):
    """Strictly load new weights or migrate legacy leaves after prevalidation.

    Legacy checkpoints have no decoder weights. Both initialized decoders are
    retained and are unused during inference.
    """
    kind, state = _prepare_model(model, checkpoint_dict)
    if kind == "sgfnet":
        model.load_state_dict(state, strict=True)
    else:
        warnings.warn(
            "Legacy checkpoint: se_hfr.auxiliary_decoder and "
            "se_hfr.primary_decoder retain their initialized weights; "
            "these decoders are unused during inference.",
            UserWarning,
            stacklevel=2,
        )
        for old_name, new_name in LEGACY_KEY_MAP.items():
            prefix = new_name + "."
            leaf_state = {
                key[len(prefix):]: value for key, value in state.items()
                if key.startswith(prefix)
            }
            model.get_submodule(new_name).load_state_dict(leaf_state, strict=True)
    return kind


def _safe_value(value, context="checkpoint"):
    """Reject custom objects rather than producing an unsafe-to-load file."""
    if value is None or type(value) in (str, int, float, bool, bytes):
        return
    if type(value) is torch.Tensor:
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if type(key) not in (str, int, float, bool, bytes):
                raise ValueError(f"{context}: unsupported dictionary key")
            _safe_value(item, f"{context}.{key}")
        return
    if type(value) in (list, tuple):
        for item in value:
            _safe_value(item, context)
        return
    raise ValueError(f"{context}: unsupported value type {type(value).__name__}")


def save_checkpoint(path, model, epoch, config):
    """Atomically save model weights and training metadata for inference."""
    if type(epoch) is not int or epoch <= 0:
        raise ValueError("epoch must be a positive integer")
    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary")
    checkpoint = {
        "format_version": 1,
        "model": model.state_dict(),
        "epoch": epoch,
        "config": config,
    }
    _safe_value(checkpoint)
    destination = os.path.abspath(os.fspath(path))
    descriptor, temporary = tempfile.mkstemp(
        prefix="." + os.path.basename(destination) + ".", suffix=".tmp",
        dir=os.path.dirname(destination),
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
