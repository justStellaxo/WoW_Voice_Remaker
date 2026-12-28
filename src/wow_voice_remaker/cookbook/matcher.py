"""Hardware-aware cookbook preset loader and VRAM/disk compatibility matcher.

Evaluates predefined Odysseus-style model stacks (`recipes/cookbook_presets.json`)
and individual validated model recipes (`recipes/models.json`) against detected
GPU VRAM, free disk space, and FFmpeg availability.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.presets import get_preset
from wow_voice_remaker.config import default_recipes_dir
from wow_voice_remaker.cookbook.model_files import has_verified_receipt
from wow_voice_remaker.domain import (
    DoctorReport,
    ModelRecipe,
    ModelTier,
    RecipeValidationError,
)
from wow_voice_remaker.recipes.registry import RecipeRegistry

_PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_PERMISSIVE_LICENSE_PREFIXES = ("MIT", "Apache-2.0", "BSD", "ISC", "Internal-Testing-Only")

_DISCLOSURE_EXPLANATIONS: dict[str, str] = {
    "fish_community_attribution": (
        "Attribution required: Fish Audio Community License requires attribution in "
        "exported manifests and release notes."
    ),
    "revenue_cap_notice": (
        "Revenue-cap clause: Fish Audio Community License permits free commercial use "
        "only below USD 500,000 annual gross revenue."
    ),
    "no_third_party_tts_api": (
        "Hosted API restriction: Fish Audio Community License prohibits reselling outputs "
        "as a third-party hosted TTS API."
    ),
    "perth_watermark": (
        "Embedded PerTh watermark: generated audio embeds a Resemble AI PerTh watermark "
        "that must be disclosed in exported manifests."
    ),
    "verify_weight_and_dataset_terms": (
        "Verify weight/dataset terms: source code is Apache-2.0; confirm exact weight "
        "and dataset license terms before redistribution."
    ),
    "non_commercial_weights": (
        "Non-commercial weights: the source code is Apache-2.0, but the model weights are "
        "CC-BY-NC. Do not use the generated audio commercially."
    ),
    "higgs_audio_tokenizer_terms": (
        "Bundled audio tokenizer: the Boson Higgs Audio 2 Community License adds attribution "
        "and usage limits. Read audio_tokenizer/LICENSE before redistribution."
    ),
    "synthetic_test_audio": (
        "Synthetic test audio: produces deterministic CPU test waveforms only, not neural speech."
    ),
}


class FitStatus(StrEnum):
    """Hardware compatibility classification for a cookbook preset or model recipe."""

    RECOMMENDED = "recommended"
    COMPATIBLE = "compatible"
    CPU_READY = "cpu_ready"
    NEEDS_MORE_VRAM = "needs_more_vram"
    INSUFFICIENT_DISK = "insufficient_disk"


_FIT_SORT_RANK: dict[FitStatus, int] = {
    FitStatus.RECOMMENDED: 0,
    FitStatus.COMPATIBLE: 1,
    FitStatus.CPU_READY: 2,
    FitStatus.NEEDS_MORE_VRAM: 3,
    FitStatus.INSUFFICIENT_DISK: 4,
}


def format_cookbook_disclosure(code: str) -> str:
    """Return a clear user-facing explanation for a disclosure code."""
    cleaned = code.strip()
    if cleaned in _DISCLOSURE_EXPLANATIONS:
        return _DISCLOSURE_EXPLANATIONS[cleaned]
    return f"Required disclosure ({cleaned}): review upstream license terms before use."


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Detected or simulated workstation hardware capabilities."""

    gpu_name: str | None
    vram_total_mb: int | None
    vram_free_mb: int | None
    disk_free_gb: float
    ffmpeg_available: bool
    cpu_only: bool

    @property
    def vram_total_gb(self) -> float:
        if self.cpu_only or self.vram_total_mb is None or self.vram_total_mb <= 0:
            return 0.0
        return round(self.vram_total_mb / 1024.0, 2)

    @property
    def vram_free_gb(self) -> float:
        if self.cpu_only or self.vram_free_mb is None or self.vram_free_mb <= 0:
            return 0.0
        return round(self.vram_free_mb / 1024.0, 2)

    @property
    def effective_vram_gb(self) -> float:
        """Primary VRAM budget in GiB used for compatibility checks."""
        if self.cpu_only:
            return 0.0
        if self.vram_total_mb is not None and self.vram_total_mb > 0:
            return self.vram_total_gb
        if self.vram_free_mb is not None and self.vram_free_mb > 0:
            return self.vram_free_gb
        return 0.0

    @classmethod
    def from_doctor_report(cls, report: DoctorReport) -> HardwareProfile:
        """Build a HardwareProfile from a :class:`DoctorReport`."""
        has_gpu = (
            report.gpu_name is not None
            and report.vram_total_mb is not None
            and report.vram_total_mb > 0
        )
        return cls(
            gpu_name=report.gpu_name if has_gpu else None,
            vram_total_mb=report.vram_total_mb if has_gpu else None,
            vram_free_mb=report.vram_free_mb if has_gpu else None,
            disk_free_gb=float(report.disk_free_gb),
            ffmpeg_available=bool(report.ffmpeg_path and report.ffprobe_path),
            cpu_only=not has_gpu,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "vram_total_gb": self.vram_total_gb,
            "vram_free_gb": self.vram_free_gb,
            "disk_free_gb": round(self.disk_free_gb, 2),
            "ffmpeg_available": self.ffmpeg_available,
            "cpu_only": self.cpu_only,
        }


@dataclass(frozen=True, slots=True)
class CookbookPreset:
    """Validated curated stack from `recipes/cookbook_presets.json`."""

    id: str
    title: str
    tagline: str
    recommended_for: str
    min_vram_gb: float
    recommended_vram_gb: float
    estimated_disk_gb: float
    tts_recipe_id: str
    voice_design_recipe_id: str | None = None
    text_recipe_id: str | None = None
    asr_recipe_id: str | None = None
    mastering_preset_id: str = "classic_voiceover_mp3_64k"
    worker_packages: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    one_click_ready: bool = True

    def recipe_ids(self) -> tuple[str, ...]:
        """Return unique ordered model recipe IDs required by this preset."""
        ordered: list[str] = []
        for candidate in (
            self.tts_recipe_id,
            self.voice_design_recipe_id,
            self.text_recipe_id,
            self.asr_recipe_id,
        ):
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        return tuple(ordered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "tagline": self.tagline,
            "recommended_for": self.recommended_for,
            "min_vram_gb": self.min_vram_gb,
            "recommended_vram_gb": self.recommended_vram_gb,
            "estimated_disk_gb": self.estimated_disk_gb,
            "tts_recipe_id": self.tts_recipe_id,
            "voice_design_recipe_id": self.voice_design_recipe_id,
            "text_recipe_id": self.text_recipe_id,
            "asr_recipe_id": self.asr_recipe_id,
            "recipe_ids": list(self.recipe_ids()),
            "mastering_preset_id": self.mastering_preset_id,
            "worker_packages": list(self.worker_packages),
            "tags": list(self.tags),
            "one_click_ready": self.one_click_ready,
        }


@dataclass(frozen=True, slots=True)
class LicenseSummary:
    """Aggregated upstream license, remote-code, and disclosure summary."""

    licenses: tuple[str, ...]
    license_urls: tuple[str, ...]
    commercial_allowed: bool
    requires_remote_code: bool
    requires_auth: bool
    disclosures: tuple[str, ...]
    disclosure_messages: tuple[str, ...]
    has_conditional_terms: bool
    summary_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "licenses": list(self.licenses),
            "license_urls": list(self.license_urls),
            "commercial_allowed": self.commercial_allowed,
            "requires_remote_code": self.requires_remote_code,
            "requires_auth": self.requires_auth,
            "disclosures": list(self.disclosures),
            "disclosure_messages": list(self.disclosure_messages),
            "has_conditional_terms": self.has_conditional_terms,
            "summary_text": self.summary_text,
        }


@dataclass(frozen=True, slots=True)
class CookbookMatch:
    """Hardware compatibility evaluation result for a cookbook preset or model recipe."""

    kind: str
    id: str
    title: str
    fit_status: FitStatus
    badge_text: str
    reason: str
    vram_required_gb: float
    vram_recommended_gb: float
    vram_headroom_gb: float
    estimated_disk_gb: float
    disk_headroom_gb: float
    license_summary: LicenseSummary
    preset: CookbookPreset | None = None
    recipe: ModelRecipe | None = None
    recipes: tuple[ModelRecipe, ...] = ()
    installed: bool = False
    installed_recipe_ids: tuple[str, ...] = ()
    missing_recipe_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "title": self.title,
            "fit_status": self.fit_status.value,
            "badge_text": self.badge_text,
            "reason": self.reason,
            "vram_required_gb": self.vram_required_gb,
            "vram_recommended_gb": self.vram_recommended_gb,
            "vram_headroom_gb": self.vram_headroom_gb,
            "estimated_disk_gb": self.estimated_disk_gb,
            "disk_headroom_gb": self.disk_headroom_gb,
            "license_summary": self.license_summary.to_dict(),
            "preset": self.preset.to_dict() if self.preset is not None else None,
            "recipe": self.recipe.to_dict() if self.recipe is not None else None,
            "recipes": [r.to_dict() for r in self.recipes],
            "installed": self.installed,
            "installed_recipe_ids": list(self.installed_recipe_ids),
            "missing_recipe_ids": list(self.missing_recipe_ids),
        }


def default_cookbook_presets_path() -> Path:
    """Return the path to `recipes/cookbook_presets.json`."""
    return default_recipes_dir() / "cookbook_presets.json"


def _require_str(raw: dict[str, Any], key: str, *, ctx: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RecipeValidationError(f"{ctx}: field {key!r} must be a non-empty string")
    return value.strip()


def _optional_str(raw: dict[str, Any], key: str, *, ctx: str) -> str | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise RecipeValidationError(f"{ctx}: field {key!r} must be null or a non-empty string")
    return value.strip()


def _require_non_neg_float(raw: dict[str, Any], key: str, *, ctx: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RecipeValidationError(f"{ctx}: field {key!r} must be a finite number >= 0")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise RecipeValidationError(f"{ctx}: field {key!r} must be a finite number >= 0")
    return out


def _require_str_list(raw: dict[str, Any], key: str, *, ctx: str) -> tuple[str, ...]:
    value = raw.get(key)
    if not isinstance(value, list):
        raise RecipeValidationError(f"{ctx}: field {key!r} must be a list of strings")
    items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise RecipeValidationError(f"{ctx}: {key}[{idx}] must be a non-empty string")
        items.append(item.strip())
    return tuple(items)


def _validate_preset_dict(
    raw: Any,
    *,
    registry: RecipeRegistry | None,
) -> CookbookPreset:
    if not isinstance(raw, dict):
        raise RecipeValidationError("Cookbook preset entry must be a JSON object")
    raw_id = raw.get("id")
    ctx = f"cookbook_preset[{raw_id!r}]"
    preset_id = _require_str(raw, "id", ctx=ctx)
    if not _PRESET_ID_RE.match(preset_id):
        raise RecipeValidationError(f"{ctx}: invalid preset id {preset_id!r}")
    ctx = f"cookbook_preset[{preset_id}]"

    title = _require_str(raw, "title", ctx=ctx)
    tagline = _require_str(raw, "tagline", ctx=ctx)
    recommended_for = _require_str(raw, "recommended_for", ctx=ctx)
    min_vram_gb = _require_non_neg_float(raw, "min_vram_gb", ctx=ctx)
    recommended_vram_gb = _require_non_neg_float(raw, "recommended_vram_gb", ctx=ctx)
    if recommended_vram_gb < min_vram_gb:
        raise RecipeValidationError(
            f"{ctx}: recommended_vram_gb ({recommended_vram_gb}) cannot be less than "
            f"min_vram_gb ({min_vram_gb})"
        )
    estimated_disk_gb = _require_non_neg_float(raw, "estimated_disk_gb", ctx=ctx)

    tts_recipe_id = _require_str(raw, "tts_recipe_id", ctx=ctx)
    voice_design_recipe_id = _optional_str(raw, "voice_design_recipe_id", ctx=ctx)
    text_recipe_id = _optional_str(raw, "text_recipe_id", ctx=ctx)
    asr_recipe_id = _optional_str(raw, "asr_recipe_id", ctx=ctx)
    mastering_preset_id = _require_str(raw, "mastering_preset_id", ctx=ctx)
    worker_packages = _require_str_list(raw, "worker_packages", ctx=ctx)
    tags = _require_str_list(raw, "tags", ctx=ctx)

    one_click_ready = raw.get("one_click_ready")
    if not isinstance(one_click_ready, bool):
        raise RecipeValidationError(f"{ctx}: field 'one_click_ready' must be a boolean")

    try:
        get_preset(mastering_preset_id)
    except KeyError as exc:
        raise RecipeValidationError(
            f"{ctx}: unknown mastering_preset_id {mastering_preset_id!r}"
        ) from exc

    preset = CookbookPreset(
        id=preset_id,
        title=title,
        tagline=tagline,
        recommended_for=recommended_for,
        min_vram_gb=min_vram_gb,
        recommended_vram_gb=recommended_vram_gb,
        estimated_disk_gb=estimated_disk_gb,
        tts_recipe_id=tts_recipe_id,
        voice_design_recipe_id=voice_design_recipe_id,
        text_recipe_id=text_recipe_id,
        asr_recipe_id=asr_recipe_id,
        mastering_preset_id=mastering_preset_id,
        worker_packages=worker_packages,
        tags=tags,
        one_click_ready=one_click_ready,
    )

    if registry is not None:
        for ref_id in preset.recipe_ids():
            if ref_id not in registry:
                raise RecipeValidationError(
                    f"{ctx}: references unknown model recipe id {ref_id!r}"
                )

    return preset


def load_cookbook_presets(
    path: Path | str | None = None,
    *,
    registry: RecipeRegistry | None = None,
) -> tuple[CookbookPreset, ...]:
    """Load and validate Odysseus-style presets from `recipes/cookbook_presets.json`."""
    file_path = Path(path).expanduser() if path is not None else default_cookbook_presets_path()
    if not file_path.is_file():
        raise RecipeValidationError(f"Cookbook presets file not found: {file_path}")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecipeValidationError(
            f"Failed to parse cookbook presets JSON at {file_path}: {exc}"
        ) from exc

    if isinstance(payload, dict):
        entries = payload.get("presets")
        if not isinstance(entries, list):
            raise RecipeValidationError(
                f"Cookbook presets file {file_path} must contain a top-level 'presets' list"
            )
    elif isinstance(payload, list):
        entries = payload
    else:
        raise RecipeValidationError(
            f"Cookbook presets file {file_path} must be a JSON object or list"
        )

    effective_registry = registry if registry is not None else RecipeRegistry.load_default()
    presets: list[CookbookPreset] = []
    seen_ids: set[str] = set()
    for entry in entries:
        preset = _validate_preset_dict(entry, registry=effective_registry)
        if preset.id in seen_ids:
            raise RecipeValidationError(f"Duplicate cookbook preset id: {preset.id!r}")
        seen_ids.add(preset.id)
        presets.append(preset)

    return tuple(presets)


def summarize_licenses(recipes: Sequence[ModelRecipe]) -> LicenseSummary:
    """Summarize combined license, remote-code, and disclosure notices for recipes."""
    licenses: list[str] = []
    license_urls: list[str] = []
    disclosures: list[str] = []
    seen_lic: set[str] = set()
    seen_url: set[str] = set()
    seen_disc: set[str] = set()

    commercial_allowed = True
    requires_remote_code = False
    requires_auth = False
    has_conditional = False

    for recipe in recipes:
        if recipe.license_id not in seen_lic:
            seen_lic.add(recipe.license_id)
            licenses.append(recipe.license_id)
        if recipe.license_url not in seen_url:
            seen_url.add(recipe.license_url)
            license_urls.append(recipe.license_url)

        if not recipe.commercial_allowed:
            commercial_allowed = False
            has_conditional = True
        if recipe.requires_remote_code:
            requires_remote_code = True
            has_conditional = True
        if recipe.requires_auth:
            requires_auth = True

        if not any(recipe.license_id.startswith(p) for p in _PERMISSIVE_LICENSE_PREFIXES):
            has_conditional = True

        for raw_code in (*recipe.disclosure_requirements, *recipe.capabilities.disclosures):
            code = raw_code.strip()
            if code and code not in seen_disc:
                seen_disc.add(code)
                disclosures.append(code)
                if code != "synthetic_test_audio":
                    has_conditional = True

    messages = tuple(format_cookbook_disclosure(code) for code in disclosures)
    lic_label = " + ".join(licenses) if licenses else "Unknown"
    if not commercial_allowed:
        summary = f"{lic_label} (Non-commercial restrictions apply)"
    elif has_conditional:
        summary = f"{lic_label} (Review conditions & disclosures before release)"
    else:
        summary = f"{lic_label} (Permissive open weights)"

    return LicenseSummary(
        licenses=tuple(licenses),
        license_urls=tuple(license_urls),
        commercial_allowed=commercial_allowed,
        requires_remote_code=requires_remote_code,
        requires_auth=requires_auth,
        disclosures=tuple(disclosures),
        disclosure_messages=messages,
        has_conditional_terms=has_conditional,
        summary_text=summary,
    )


def _estimate_model_disk_gb(recipe: ModelRecipe) -> float:
    if recipe.expected_size_bytes is not None:
        return round(recipe.expected_size_bytes / (1024**3), 2)
    if recipe.vram_estimate_gb <= 0.0:
        return 0.0
    return round(max(1.0, recipe.vram_estimate_gb * 1.1), 1)


def is_recipe_installed(recipe: ModelRecipe, models_root: Path | str | None) -> bool:
    """Return True if a recipe is built-in synthetic or has a verified provision receipt."""
    if recipe.default_tier == ModelTier.TESTING_MOCK:
        return True
    if models_root is None:
        return False
    return has_verified_receipt(recipe, Path(models_root).expanduser())


def _classify_fit(
    hardware: HardwareProfile,
    *,
    min_vram_gb: float,
    recommended_vram_gb: float,
    estimated_disk_gb: float,
    demote_to_compatible: bool,
) -> tuple[FitStatus, str, str, float, float]:
    avail_vram = hardware.effective_vram_gb
    vram_headroom = round(avail_vram - min_vram_gb, 2)
    disk_headroom = round(hardware.disk_free_gb - estimated_disk_gb, 2)

    if hardware.disk_free_gb < estimated_disk_gb:
        badge = (
            f"Insufficient Disk (needs {estimated_disk_gb:.1f} GB, "
            f"{hardware.disk_free_gb:.1f} GB free)"
        )
        reason = (
            f"Requires ~{estimated_disk_gb:.1f} GB of free disk space, "
            f"but only {hardware.disk_free_gb:.1f} GB is available."
        )
        return FitStatus.INSUFFICIENT_DISK, badge, reason, vram_headroom, disk_headroom

    if min_vram_gb <= 0.0:
        badge = "CPU Ready (0 GB VRAM)"
        reason = "Runs purely on CPU with zero GPU VRAM required."
        return FitStatus.CPU_READY, badge, reason, round(avail_vram, 2), disk_headroom

    if hardware.cpu_only or avail_vram < min_vram_gb:
        if hardware.cpu_only:
            badge = f"Needs GPU ({min_vram_gb:.1f} GB VRAM)"
            reason = (
                f"No supported CUDA GPU detected; requires at least "
                f"{min_vram_gb:.1f} GB VRAM."
            )
        else:
            badge = f"Needs {min_vram_gb:.1f} GB VRAM ({avail_vram:.1f} GB detected)"
            reason = (
                f"Detected {avail_vram:.1f} GB VRAM is {abs(vram_headroom):.1f} GB "
                f"below the {min_vram_gb:.1f} GB minimum."
            )
        return FitStatus.NEEDS_MORE_VRAM, badge, reason, vram_headroom, disk_headroom

    if avail_vram >= recommended_vram_gb and not demote_to_compatible:
        badge = f"Recommended (+{vram_headroom:.1f} GB VRAM headroom)"
        reason = (
            f"Meets or exceeds recommended {recommended_vram_gb:.1f} GB VRAM "
            f"with {vram_headroom:.1f} GB headroom above minimum."
        )
        return FitStatus.RECOMMENDED, badge, reason, vram_headroom, disk_headroom

    if demote_to_compatible:
        badge = f"Compatible — Review Terms (+{vram_headroom:.1f} GB headroom)"
        reason = (
            f"Fits within {avail_vram:.1f} GB VRAM (+{vram_headroom:.1f} GB headroom), "
            "but carries optional/archived or conditional upstream terms."
        )
    else:
        badge = (
            f"Compatible (+{vram_headroom:.1f} GB headroom; "
            f"{recommended_vram_gb:.0f} GB ideal)"
        )
        reason = (
            f"Meets minimum {min_vram_gb:.1f} GB VRAM ({avail_vram:.1f} GB detected), "
            f"though {recommended_vram_gb:.1f} GB is recommended for peak throughput."
        )
    return FitStatus.COMPATIBLE, badge, reason, vram_headroom, disk_headroom


def evaluate_presets_fit(
    hardware: HardwareProfile,
    *,
    presets: Iterable[CookbookPreset] | None = None,
    registry: RecipeRegistry | None = None,
    models_root: Path | str | None = None,
    sort_by_fit: bool = False,
) -> list[CookbookMatch]:
    """Evaluate all curated cookbook presets against ``hardware``."""
    reg = registry if registry is not None else RecipeRegistry.load_default()
    preset_list = (
        tuple(presets) if presets is not None else load_cookbook_presets(registry=reg)
    )

    matches: list[CookbookMatch] = []
    for preset in preset_list:
        recipes = tuple(reg.get(rid) for rid in preset.recipe_ids())
        license_summary = summarize_licenses(recipes)
        tts_recipe = reg.get(preset.tts_recipe_id)
        demote = tts_recipe.default_tier in (
            ModelTier.OPTIONAL_HEAVY,
            ModelTier.ARCHIVED_REFERENCE,
        ) or not license_summary.commercial_allowed

        fit_status, badge, reason, vram_headroom, disk_headroom = _classify_fit(
            hardware,
            min_vram_gb=preset.min_vram_gb,
            recommended_vram_gb=preset.recommended_vram_gb,
            estimated_disk_gb=preset.estimated_disk_gb,
            demote_to_compatible=demote,
        )

        installed_ids = tuple(
            r.id for r in recipes if is_recipe_installed(r, models_root)
        )
        missing_ids = tuple(r.id for r in recipes if r.id not in installed_ids)

        matches.append(
            CookbookMatch(
                kind="preset",
                id=preset.id,
                title=preset.title,
                fit_status=fit_status,
                badge_text=badge,
                reason=reason,
                vram_required_gb=preset.min_vram_gb,
                vram_recommended_gb=preset.recommended_vram_gb,
                vram_headroom_gb=vram_headroom,
                estimated_disk_gb=preset.estimated_disk_gb,
                disk_headroom_gb=disk_headroom,
                license_summary=license_summary,
                preset=preset,
                recipe=tts_recipe,
                recipes=recipes,
                installed=len(missing_ids) == 0,
                installed_recipe_ids=installed_ids,
                missing_recipe_ids=missing_ids,
            )
        )

    if sort_by_fit:
        matches.sort(key=lambda m: (_FIT_SORT_RANK[m.fit_status], m.vram_required_gb))
    return matches


def evaluate_models_fit(
    hardware: HardwareProfile,
    *,
    registry: RecipeRegistry | None = None,
    models_root: Path | str | None = None,
    sort_by_fit: bool = False,
) -> list[CookbookMatch]:
    """Evaluate every individual model recipe from `recipes/models.json` against ``hardware``."""
    reg = registry if registry is not None else RecipeRegistry.load_default()
    matches: list[CookbookMatch] = []

    for recipe in reg:
        disk_gb = _estimate_model_disk_gb(recipe)
        min_vram = float(recipe.vram_estimate_gb)
        rec_vram = round(min_vram * 1.15, 1) if min_vram > 0 else 0.0
        license_summary = summarize_licenses((recipe,))
        demote = recipe.default_tier in (
            ModelTier.OPTIONAL_HEAVY,
            ModelTier.ARCHIVED_REFERENCE,
        ) or not license_summary.commercial_allowed

        fit_status, badge, reason, vram_headroom, disk_headroom = _classify_fit(
            hardware,
            min_vram_gb=min_vram,
            recommended_vram_gb=rec_vram,
            estimated_disk_gb=disk_gb,
            demote_to_compatible=demote,
        )

        installed = is_recipe_installed(recipe, models_root)
        matches.append(
            CookbookMatch(
                kind="model",
                id=recipe.id,
                title=recipe.display_name,
                fit_status=fit_status,
                badge_text=badge,
                reason=reason,
                vram_required_gb=min_vram,
                vram_recommended_gb=rec_vram,
                vram_headroom_gb=vram_headroom,
                estimated_disk_gb=disk_gb,
                disk_headroom_gb=disk_headroom,
                license_summary=license_summary,
                preset=None,
                recipe=recipe,
                recipes=(recipe,),
                installed=installed,
                installed_recipe_ids=(recipe.id,) if installed else (),
                missing_recipe_ids=() if installed else (recipe.id,),
            )
        )

    if sort_by_fit:
        matches.sort(key=lambda m: (_FIT_SORT_RANK[m.fit_status], m.vram_required_gb))
    return matches


def evaluate_cookbook_fit(
    hardware: HardwareProfile,
    *,
    presets: Iterable[CookbookPreset] | None = None,
    registry: RecipeRegistry | None = None,
    models_root: Path | str | None = None,
    include_models: bool = True,
    sort_by_fit: bool = False,
) -> list[CookbookMatch]:
    """Classify every curated preset (and optionally every individual model recipe).

    Each returned :class:`CookbookMatch` carries `kind` (`"preset"` or `"model"`),
    `fit_status`, `badge_text`, `vram_headroom_gb`, `disk_headroom_gb`, and
    `license_summary`.
    """
    reg = registry if registry is not None else RecipeRegistry.load_default()
    results = evaluate_presets_fit(
        hardware,
        presets=presets,
        registry=reg,
        models_root=models_root,
        sort_by_fit=sort_by_fit,
    )
    if include_models:
        results.extend(
            evaluate_models_fit(
                hardware,
                registry=reg,
                models_root=models_root,
                sort_by_fit=sort_by_fit,
            )
        )
    return results


__all__ = [
    "CookbookMatch",
    "CookbookPreset",
    "FitStatus",
    "HardwareProfile",
    "LicenseSummary",
    "default_cookbook_presets_path",
    "evaluate_cookbook_fit",
    "evaluate_models_fit",
    "evaluate_presets_fit",
    "format_cookbook_disclosure",
    "is_recipe_installed",
    "load_cookbook_presets",
    "summarize_licenses",
]
