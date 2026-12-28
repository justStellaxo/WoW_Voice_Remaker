"""Hardware-aware Odysseus-style model cookbook and one-click Hugging Face provisioner."""

from __future__ import annotations

from wow_voice_remaker.cookbook.downloader import (
    DownloadCancelledError,
    DownloadProgress,
    HuggingFaceProvisioner,
    LoopbackMockHFServer,
    PresetProvisionResult,
    ProvisionResult,
    default_models_root,
    load_cookbook_state,
    save_cookbook_state,
)
from wow_voice_remaker.cookbook.matcher import (
    CookbookMatch,
    CookbookPreset,
    FitStatus,
    HardwareProfile,
    LicenseSummary,
    default_cookbook_presets_path,
    evaluate_cookbook_fit,
    evaluate_models_fit,
    evaluate_presets_fit,
    is_recipe_installed,
    load_cookbook_presets,
)

__all__ = [
    "CookbookMatch",
    "CookbookPreset",
    "DownloadCancelledError",
    "DownloadProgress",
    "FitStatus",
    "HardwareProfile",
    "HuggingFaceProvisioner",
    "LicenseSummary",
    "LoopbackMockHFServer",
    "PresetProvisionResult",
    "ProvisionResult",
    "default_cookbook_presets_path",
    "default_models_root",
    "evaluate_cookbook_fit",
    "evaluate_models_fit",
    "evaluate_presets_fit",
    "is_recipe_installed",
    "load_cookbook_presets",
    "load_cookbook_state",
    "save_cookbook_state",
]
