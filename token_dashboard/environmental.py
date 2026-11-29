"""Environmental impact adapters using EcoLogits (cloud APIs) and CodeCarbon (local compute).

Design rules:
- Cloud inference estimates come from EcoLogits (`text_impacts` with legacy `llm_impacts` fallback),
  preserving operational vs. embodied impacts, water consumption (WCF), version, assumptions, and
  both warnings and errors.
- Local compute measurements come from CodeCarbon (CPU/GPU/RAM; excludes disk/network/cooling).
- Unsupported models/providers return status='not_estimated' (never silently coerced to 0.0).
- Environmental estimates are strictly separated from financial cost calculations.
- Grid-region provenance: never assume the client's local electricity mix (e.g., Quebec hydro)
  for remote cloud API inference unless `datacenter_location` is verified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.metadata
import inspect
import re
import time
from typing import Any


@dataclass(frozen=True)
class CloudEnvironmentalEstimate:
    provider: str
    model: str
    status: str  # "estimated" or "not_estimated"
    energy_kwh: float | None = None
    gwp_kgco2eq: float | None = None
    wcf_liters: float | None = None
    usage_energy_kwh: float | None = None
    usage_gwp_kgco2eq: float | None = None
    embodied_gwp_kgco2eq: float | None = None
    datacenter_location: str | None = None
    library: str = "ecologits"
    library_version: str = "not_installed"
    warnings: list[str] = field(default_factory=list)
    assumptions: str = (
        "EcoLogits models cloud inference infrastructure (operational + embodied impacts) "
        "and excludes non-text modalities, TPUs, networking, and storage. "
        "Do not substitute client-local electricity mix (e.g., Quebec hydro) unless inference runs in that region."
    )


@dataclass(frozen=True)
class LocalEnergyMeasurement:
    status: str  # "measured" or "not_measured"
    energy_kwh: float | None = None
    emissions_kgco2eq: float | None = None
    duration_s: float = 0.0
    library: str = "codecarbon"
    library_version: str = "not_installed"
    boundary_note: str = (
        "CodeCarbon tracks local CPU, GPU, and RAM power (RAPL/NVML or load fallback); "
        "excludes disk I/O, networking, displays, and external cooling."
    )
    error: str | None = None


def _extract_midpoint(metric: Any) -> float | None:
    if metric is None:
        return None
    val = getattr(metric, "value", None)
    if val is None:
        return None
    if hasattr(val, "min") and hasattr(val, "max"):
        return float((val.min + val.max) / 2.0)
    return float(val)


def _format_diagnostic(item: Any) -> str:
    if isinstance(item, dict):
        code = item.get("code", "")
        msg = item.get("message", str(item))
        return f"[{code}] {msg}" if code else str(msg)
    code = getattr(item, "code", "")
    msg = getattr(item, "message", None)
    if msg:
        return f"[{code}] {msg}" if code else str(msg)
    return str(item)


_NAMESPACE_MAP = {
    "openai": "openai",
    "anthropic": "anthropic",
    "mistral": "mistralai",
    "mistralai": "mistralai",
    "google": "google",
    "google_genai": "google",
    "cohere": "cohere",
}

_LEGACY_PROVIDER_MAP = {
    "openai": "openai",
    "anthropic": "anthropic",
    "mistral": "mistralai",
    "mistralai": "mistralai",
    "google": "google_genai",
    "google_genai": "google_genai",
    "cohere": "cohere",
}


def _resolve_namespaced_model(provider: str, model_name: str) -> tuple[str | None, str | None]:
    """Return (namespaced_model_id, hosting_provider_or_none) for EcoLogits `text_impacts`."""
    prov_low = (provider or "").strip().lower()
    raw_mod = (model_name or "").strip()

    if "/" in raw_mod:
        ns_raw, base_mod = raw_mod.split("/", 1)
        ns = _NAMESPACE_MAP.get(ns_raw.lower(), ns_raw.lower())
        if ns == "anthropic" and "." in base_mod:
            base_mod = re.sub(r"(?<=\d)\.(?=\d)", "-", base_mod)
        host_prov = _NAMESPACE_MAP.get(prov_low)  # None for openrouter / nous_portal -> uses developer default
        return f"{ns}/{base_mod}", host_prov

    ns = _NAMESPACE_MAP.get(prov_low)
    if not ns:
        return None, None
    base_mod = re.sub(r"(?<=\d)\.(?=\d)", "-", raw_mod) if ns == "anthropic" and "." in raw_mod else raw_mod
    return f"{ns}/{base_mod}", ns


def estimate_cloud_impact(
    provider: str,
    model_name: str,
    output_tokens: int,
    request_latency_s: float = 1.0,
    input_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    datacenter_location: str | None = None,
    datacenter_pue: float | None = None,
    datacenter_wue: float | None = None,
) -> CloudEnvironmentalEstimate:
    """Estimate cloud LLM environmental impact via EcoLogits if installed and supported."""
    text_impacts_fn = None
    llm_impacts_fn = None
    try:
        version = importlib.metadata.version("ecologits")
        try:
            from ecologits.estimations import text_impacts  # type: ignore

            text_impacts_fn = text_impacts
        except ImportError:
            from ecologits.tracers.utils import llm_impacts  # type: ignore

            llm_impacts_fn = llm_impacts
    except Exception:
        return CloudEnvironmentalEstimate(
            provider=provider,
            model=model_name,
            status="not_estimated",
            datacenter_location=datacenter_location,
            warnings=["ecologits package is not installed; install with `pip install ecologits`."],
        )

    namespaced_id, host_prov = _resolve_namespaced_model(provider, model_name)
    legacy_prov = _LEGACY_PROVIDER_MAP.get((provider or "").lower())

    if text_impacts_fn is not None and not namespaced_id:
        return CloudEnvironmentalEstimate(
            provider=provider,
            model=model_name,
            status="not_estimated",
            datacenter_location=datacenter_location,
            library_version=version,
            warnings=[f"Provider '{provider}' is not mapped in EcoLogits."],
        )
    if text_impacts_fn is None and not legacy_prov:
        return CloudEnvironmentalEstimate(
            provider=provider,
            model=model_name,
            status="not_estimated",
            datacenter_location=datacenter_location,
            library_version=version,
            warnings=[f"Provider '{provider}' is not mapped in EcoLogits."],
        )

    try:
        if text_impacts_fn is not None:
            assert namespaced_id is not None
            c_read = max(0, int(cache_read_tokens))
            c_write = max(0, int(cache_write_tokens))
            eff_in = max(0, int(input_tokens), c_read + c_write)
            kwargs: dict[str, Any] = {
                "model_name": namespaced_id,
                "input_tokens": eff_in,
                "output_tokens": max(1, int(output_tokens)),
                "provider": host_prov,
                "request_latency": max(0.01, float(request_latency_s)),
            }
            if c_read > 0:
                kwargs["cache_read_tokens"] = c_read
            if c_write > 0:
                kwargs["cache_write_tokens"] = c_write
            if datacenter_location:
                kwargs["datacenter_location"] = datacenter_location
            if datacenter_pue is not None:
                kwargs["datacenter_pue"] = float(datacenter_pue)
            if datacenter_wue is not None:
                kwargs["datacenter_wue"] = float(datacenter_wue)
            impacts = text_impacts_fn(**kwargs)
            reported_provider = host_prov or namespaced_id.split("/", 1)[0]
        else:
            assert llm_impacts_fn is not None and legacy_prov is not None
            clean_mod = model_name.split("/")[-1].strip() if "/" in model_name else model_name.strip()
            impacts = llm_impacts_fn(
                provider=legacy_prov,
                model_name=clean_mod,
                output_token_count=max(1, int(output_tokens)),
                request_latency=max(0.01, float(request_latency_s)),
            )
            reported_provider = legacy_prov

        if impacts is None:
            return CloudEnvironmentalEstimate(
                provider=reported_provider,
                model=model_name,
                status="not_estimated",
                datacenter_location=datacenter_location,
                library_version=version,
                warnings=[f"Model '{model_name}' is not supported by EcoLogits {version}."],
            )

        energy_kwh = _extract_midpoint(getattr(impacts, "energy", None))
        gwp_kg = _extract_midpoint(getattr(impacts, "gwp", None))
        wcf_l = _extract_midpoint(getattr(impacts, "wcf", None))

        usage_block = getattr(impacts, "usage", None)
        embodied_block = getattr(impacts, "embodied", None)
        usage_e_kwh = _extract_midpoint(getattr(usage_block, "energy", None)) if usage_block else None
        usage_gwp_kg = _extract_midpoint(getattr(usage_block, "gwp", None)) if usage_block else None
        embodied_gwp_kg = _extract_midpoint(getattr(embodied_block, "gwp", None)) if embodied_block else None

        diagnostics: list[str] = []
        for w in getattr(impacts, "warnings", None) or []:
            diagnostics.append(_format_diagnostic(w))
        for err in getattr(impacts, "errors", None) or []:
            diagnostics.append(_format_diagnostic(err))

        if energy_kwh is None and not diagnostics:
            diagnostics.append(f"Model '{model_name}' returned no energy estimate in EcoLogits {version}.")

        return CloudEnvironmentalEstimate(
            provider=reported_provider,
            model=model_name,
            status="estimated" if energy_kwh is not None else "not_estimated",
            energy_kwh=energy_kwh,
            gwp_kgco2eq=gwp_kg,
            wcf_liters=wcf_l,
            usage_energy_kwh=usage_e_kwh,
            usage_gwp_kgco2eq=usage_gwp_kg,
            embodied_gwp_kgco2eq=embodied_gwp_kg,
            datacenter_location=datacenter_location,
            library_version=version,
            warnings=diagnostics,
        )
    except Exception as exc:
        return CloudEnvironmentalEstimate(
            provider=provider,
            model=model_name,
            status="not_estimated",
            datacenter_location=datacenter_location,
            library_version=version,
            warnings=[f"EcoLogits estimation unavailable: {exc}"],
        )


class LocalCodeCarbonTracker:
    """Context manager to measure local compute energy/emissions with CodeCarbon."""

    def __init__(self, project_name: str = "thermdash_local_eval"):
        self.project_name = project_name
        self._tracker: Any = None
        self._start: float = 0.0
        self.result: LocalEnergyMeasurement | None = None

    def __enter__(self) -> "LocalCodeCarbonTracker":
        self._start = time.perf_counter()
        try:
            from codecarbon import EmissionsTracker  # type: ignore

            sig = inspect.signature(EmissionsTracker.__init__)
            if "output_methods" in sig.parameters:
                self._tracker = EmissionsTracker(
                    project_name=self.project_name,
                    output_methods=[],
                    log_level="error",
                )
            else:
                self._tracker = EmissionsTracker(
                    project_name=self.project_name,
                    save_to_file=False,
                    log_level="error",
                )
            self._tracker.start()
        except Exception as exc:
            self._tracker = None
            self.result = LocalEnergyMeasurement(
                status="not_measured",
                error=f"CodeCarbon unavailable: {exc}",
            )
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        duration = time.perf_counter() - self._start
        if self._tracker is None:
            if self.result is None:
                self.result = LocalEnergyMeasurement(status="not_measured", duration_s=duration)
            return
        try:
            version = importlib.metadata.version("codecarbon")
            emissions = self._tracker.stop()
            energy = getattr(self._tracker, "_total_energy", None)
            energy_kwh = float(energy.kWh) if energy is not None and hasattr(energy, "kWh") else None
            self.result = LocalEnergyMeasurement(
                status="measured",
                energy_kwh=energy_kwh,
                emissions_kgco2eq=float(emissions) if emissions is not None else None,
                duration_s=duration,
                library_version=version,
            )
        except Exception as exc:
            self.result = LocalEnergyMeasurement(
                status="not_measured",
                duration_s=duration,
                error=f"CodeCarbon stop failed: {exc}",
            )
