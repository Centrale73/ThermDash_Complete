"""Loader and lookup module for LLM energy constants."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Union
import warnings

from .thermodynamics import EnergyConstants, MissingEnergyConstantsError

_DEFAULT_ENERGY_JSON = Path(__file__).parent.parent / "energy.json"
_CACHE: dict[str, tuple[float, dict]] = {}


def _get_raw_data(path: Path) -> dict:
    resolved = path.resolve()
    key = str(resolved)
    if not resolved.exists():
        raise FileNotFoundError(f"Energy constants file not found: {resolved}")
    mtime = resolved.stat().st_mtime
    cached = _CACHE.get(key)
    if cached is None or cached[0] != mtime:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        _CACHE[key] = (mtime, data)
    return _CACHE[key][1]


def _strip_provider_and_snapshot(model_id: str) -> tuple[str, str]:
    """Return (provider_stripped, snapshot_stripped) variants of a model identifier."""
    provider_stripped = model_id.split("/")[-1].strip() if "/" in model_id else model_id.strip()
    snapshot_stripped = re.sub(r"-(\d{4}-\d{2}-\d{2}|\d{8}|\d{4}|latest)$", "", provider_stripped)
    return provider_stripped, snapshot_stripped


def _build_constants(model_id: str, m: dict) -> EnergyConstants:
    e_cache_raw = m.get("e_cache_read")
    return EnergyConstants(
        model=model_id,
        gpu=m["gpu"],
        e_prefill=float(m["e_prefill"]),
        e_decode=float(m["e_decode"]),
        kappa=float(m.get("kappa", 1.0)),
        source=str(m.get("source", "")),
        measured=bool(m.get("measured", False)),
        is_reasoning=bool(m.get("is_reasoning", False)),
        reasoning_multiplier=float(m.get("reasoning_multiplier", 1.0)),
        iqr_low=float(m.get("iqr_low", 0.52)),
        iqr_high=float(m.get("iqr_high", 1.94)),
        quantization=str(m.get("quantization", "fp16")),
        e_cache_read=float(e_cache_raw) if e_cache_raw is not None else None,
    )


def lookup(
    model_id: str | None,
    path: Union[str, Path, None] = None,
) -> EnergyConstants:
    """Look up EnergyConstants for a model identifier (supports provider/model and date snapshots)."""
    if not model_id or not str(model_id).strip():
        raise MissingEnergyConstantsError("Model identifier is empty or None")

    raw_id = str(model_id).strip()
    json_path = Path(path) if path else _DEFAULT_ENERGY_JSON
    data = _get_raw_data(json_path)
    models = data.get("models", {})

    if raw_id in models:
        return _build_constants(raw_id, models[raw_id])

    provider_stripped, snapshot_stripped = _strip_provider_and_snapshot(raw_id)
    dot_variant = re.sub(r"(?<=\d)-(?=\d)", ".", snapshot_stripped)
    hyphen_variant = re.sub(r"(?<=\d)\.(?=\d)", "-", snapshot_stripped)
    for candidate in (provider_stripped, snapshot_stripped, dot_variant, hyphen_variant):
        if candidate and candidate in models:
            return _build_constants(raw_id, models[candidate])

    model_lower = snapshot_stripped.lower()
    matched_key = None
    longest_len = 0
    for key in models:
        key_lower = key.lower()
        if model_lower.startswith(key_lower) or key_lower.startswith(model_lower):
            if len(key_lower) > longest_len:
                matched_key = key
                longest_len = len(key_lower)

    if matched_key is not None:
        warnings.warn(
            f"Fuzzy energy constants fallback: '{raw_id}' matched '{matched_key}'",
            UserWarning,
            stacklevel=2,
        )
        return _build_constants(raw_id, models[matched_key])

    raise MissingEnergyConstantsError(f"No energy constants found for model '{raw_id}'")


def all_constants(path: Union[str, Path, None] = None) -> list[EnergyConstants]:
    """Return EnergyConstants for all models declared in the table."""
    json_path = Path(path) if path else _DEFAULT_ENERGY_JSON
    data = _get_raw_data(json_path)
    return [_build_constants(model_id, m) for model_id, m in data.get("models", {}).items()]
