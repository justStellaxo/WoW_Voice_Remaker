"""Load and strictly validate model, archetype, and pronunciation recipes."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from wow_voice_remaker.config import default_recipes_dir
from wow_voice_remaker.domain import (
    CapabilitySet,
    ModelRecipe,
    ModelTask,
    ModelTier,
    RecipeValidationError,
    VoiceArchetype,
)

_RECIPE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ALLOWED_EXTERNAL_SCHEMES = {"http", "https"}
_ALLOWED_MOCK_SCHEMES = {"http", "https", "local", "file"}
_CAPABILITY_BOOL_FIELDS = (
    "voice_cloning",
    "voice_design",
    "reusable_prompt_extraction",
    "instruction_style_control",
    "multilingual_synthesis",
    "batch_generation",
    "streaming",
    "pronunciation_controls",
    "deterministic_seed",
    "inline_paralinguistic_tags",
    "pause_markup",
    "multi_speaker",
)


def _require_non_empty_str(raw: dict[str, Any], key: str, *, context: str) -> str:
    if key not in raw:
        raise RecipeValidationError(f"{context}: missing required field {key!r}")
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise RecipeValidationError(f"{context}: field {key!r} must be a non-empty string")
    return value.strip()


def _require_bool(raw: dict[str, Any], key: str, *, context: str) -> bool:
    if key not in raw:
        raise RecipeValidationError(f"{context}: missing required boolean field {key!r}")
    value = raw[key]
    if not isinstance(value, bool):
        raise RecipeValidationError(
            f"{context}: field {key!r} must be a boolean, got {type(value).__name__}"
        )
    return value


def _require_str_tuple(raw: dict[str, Any], key: str, *, context: str) -> tuple[str, ...]:
    if key not in raw:
        raise RecipeValidationError(f"{context}: missing required list field {key!r}")
    value = raw[key]
    if not isinstance(value, list):
        raise RecipeValidationError(f"{context}: field {key!r} must be a list of strings")
    items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise RecipeValidationError(
                f"{context}: field {key!r}[{idx}] must be a non-empty string"
            )
        items.append(item.strip())
    return tuple(items)


def _validate_url(url: str, *, allow_local: bool, context: str, field: str) -> str:
    parsed = urlparse(url)
    allowed_schemes = _ALLOWED_MOCK_SCHEMES if allow_local else _ALLOWED_EXTERNAL_SCHEMES
    if parsed.scheme not in allowed_schemes:
        schemes_display = ", ".join(sorted(allowed_schemes))
        raise RecipeValidationError(
            f"{context}: field {field!r} must use a valid URL scheme ({schemes_display}), "
            f"got {url!r}"
        )
    if not (parsed.netloc or parsed.path.strip("/")):
        raise RecipeValidationError(
            f"{context}: field {field!r} is missing a host or path: {url!r}"
        )
    return url


def _validate_capabilities(
    raw_caps: Any,
    *,
    task: ModelTask,
    context: str,
) -> CapabilitySet:
    if not isinstance(raw_caps, dict):
        raise RecipeValidationError(f"{context}: field 'capabilities' must be a JSON object")

    bool_values: dict[str, bool] = {}
    for flag in _CAPABILITY_BOOL_FIELDS:
        if flag in raw_caps:
            val = raw_caps[flag]
            if not isinstance(val, bool):
                raise RecipeValidationError(
                    f"{context}: capabilities.{flag} must be a boolean, got {type(val).__name__}"
                )
            bool_values[flag] = val
        else:
            bool_values[flag] = False

    languages_raw = raw_caps.get("supported_languages", ["enUS"])
    if not isinstance(languages_raw, list) or not languages_raw:
        raise RecipeValidationError(
            f"{context}: capabilities.supported_languages must be a non-empty list of strings"
        )
    languages: list[str] = []
    for idx, lang in enumerate(languages_raw):
        if not isinstance(lang, str) or not lang.strip():
            raise RecipeValidationError(
                f"{context}: capabilities.supported_languages[{idx}] must be a non-empty string"
            )
        languages.append(lang.strip())

    sample_rate = raw_caps.get("native_sample_rate_hz", 24000 if task == ModelTask.TTS else 0)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise RecipeValidationError(
            f"{context}: capabilities.native_sample_rate_hz must be an integer"
        )
    if task == ModelTask.TTS and sample_rate <= 0:
        raise RecipeValidationError(
            f"{context}: TTS recipe must declare capabilities.native_sample_rate_hz > 0"
        )
    if sample_rate < 0:
        raise RecipeValidationError(
            f"{context}: capabilities.native_sample_rate_hz must be >= 0"
        )

    disclosures_raw = raw_caps.get("disclosures", [])
    if not isinstance(disclosures_raw, list):
        raise RecipeValidationError(
            f"{context}: capabilities.disclosures must be a list of strings"
        )
    disclosures: list[str] = []
    for idx, item in enumerate(disclosures_raw):
        if not isinstance(item, str) or not item.strip():
            raise RecipeValidationError(
                f"{context}: capabilities.disclosures[{idx}] must be a non-empty string"
            )
        disclosures.append(item.strip())

    return CapabilitySet(
        voice_cloning=bool_values["voice_cloning"],
        voice_design=bool_values["voice_design"],
        reusable_prompt_extraction=bool_values["reusable_prompt_extraction"],
        instruction_style_control=bool_values["instruction_style_control"],
        multilingual_synthesis=bool_values["multilingual_synthesis"],
        batch_generation=bool_values["batch_generation"],
        streaming=bool_values["streaming"],
        pronunciation_controls=bool_values["pronunciation_controls"],
        deterministic_seed=bool_values["deterministic_seed"],
        inline_paralinguistic_tags=bool_values["inline_paralinguistic_tags"],
        pause_markup=bool_values["pause_markup"],
        multi_speaker=bool_values["multi_speaker"],
        supported_languages=tuple(languages),
        native_sample_rate_hz=sample_rate,
        disclosures=tuple(disclosures),
    )


def _load_json_file(path: Path, *, label: str) -> Any:
    if not path.is_file():
        raise RecipeValidationError(f"{label} file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecipeValidationError(f"Failed to parse {label} JSON at {path}: {exc}") from exc


class RecipeRegistry:
    """Validated in-memory registry of model recipes from `recipes/models.json`."""

    def __init__(self, recipes: Iterable[ModelRecipe]) -> None:
        ordered: list[ModelRecipe] = []
        by_id: dict[str, ModelRecipe] = {}
        for recipe in recipes:
            if recipe.id in by_id:
                raise RecipeValidationError(f"Duplicate model recipe id: {recipe.id!r}")
            by_id[recipe.id] = recipe
            ordered.append(recipe)
        self._recipes: tuple[ModelRecipe, ...] = tuple(ordered)
        self._by_id: dict[str, ModelRecipe] = by_id

    def __len__(self) -> int:
        return len(self._recipes)

    def __iter__(self) -> Iterator[ModelRecipe]:
        return iter(self._recipes)

    def __contains__(self, recipe_id: object) -> bool:
        return isinstance(recipe_id, str) and recipe_id in self._by_id

    @staticmethod
    def validate_recipe_dict(raw: dict[str, Any]) -> ModelRecipe:
        """Validate a single raw recipe dictionary and return an immutable ModelRecipe."""
        if not isinstance(raw, dict):
            raise RecipeValidationError("Model recipe entry must be a JSON object")

        raw_id = raw.get("id")
        context = f"recipe[{raw_id!r}]" if isinstance(raw_id, str) and raw_id.strip() else "recipe"

        recipe_id = _require_non_empty_str(raw, "id", context=context)
        if not _RECIPE_ID_RE.match(recipe_id):
            raise RecipeValidationError(
                f"{context}: invalid recipe id {recipe_id!r}; must match {_RECIPE_ID_RE.pattern}"
            )
        context = f"recipe[{recipe_id}]"

        display_name = _require_non_empty_str(raw, "display_name", context=context)

        task_raw = _require_non_empty_str(raw, "task", context=context)
        try:
            task = ModelTask(task_raw)
        except ValueError as exc:
            valid_tasks = ", ".join(t.value for t in ModelTask)
            raise RecipeValidationError(
                f"{context}: invalid task {task_raw!r}; expected one of: {valid_tasks}"
            ) from exc

        tier_raw = _require_non_empty_str(raw, "default_tier", context=context)
        try:
            default_tier = ModelTier(tier_raw)
        except ValueError as exc:
            valid_tiers = ", ".join(t.value for t in ModelTier)
            raise RecipeValidationError(
                f"{context}: invalid default_tier {tier_raw!r}; expected one of: {valid_tiers}"
            ) from exc

        upstream_project = _require_non_empty_str(raw, "upstream_project", context=context)
        upstream_repo = _require_non_empty_str(raw, "upstream_repo", context=context)
        if default_tier != ModelTier.TESTING_MOCK:
            _validate_url(upstream_repo, allow_local=False, context=context, field="upstream_repo")

        model_identifier = _require_non_empty_str(raw, "model_identifier", context=context)
        license_id = _require_non_empty_str(raw, "license_id", context=context)
        license_url = _require_non_empty_str(raw, "license_url", context=context)
        _validate_url(
            license_url,
            allow_local=(default_tier == ModelTier.TESTING_MOCK),
            context=context,
            field="license_url",
        )

        commercial_allowed = _require_bool(raw, "commercial_allowed", context=context)
        if default_tier == ModelTier.PRIMARY_DEFAULT and not commercial_allowed:
            raise RecipeValidationError(
                f"{context}: non-commercial model cannot be tagged 'primary_default'"
            )

        recommended_dtype = _require_non_empty_str(raw, "recommended_dtype", context=context)
        recommended_runtime = _require_non_empty_str(raw, "recommended_runtime", context=context)

        if "vram_estimate_gb" not in raw:
            raise RecipeValidationError(f"{context}: missing required field 'vram_estimate_gb'")
        vram_raw = raw["vram_estimate_gb"]
        if isinstance(vram_raw, bool) or not isinstance(vram_raw, int | float):
            raise RecipeValidationError(f"{context}: 'vram_estimate_gb' must be a number")
        vram_estimate_gb = float(vram_raw)
        if not math.isfinite(vram_estimate_gb) or vram_estimate_gb < 0.0:
            raise RecipeValidationError(
                f"{context}: 'vram_estimate_gb' must be a finite number >= 0"
            )

        requires_remote_code = _require_bool(raw, "requires_remote_code", context=context)
        requires_auth = _require_bool(raw, "requires_auth", context=context)

        download_revision_raw = raw.get("download_revision")
        if download_revision_raw is not None:
            if not isinstance(download_revision_raw, str) or not download_revision_raw.strip():
                raise RecipeValidationError(
                    f"{context}: 'download_revision' must be null or a non-empty string"
                )
            download_revision: str | None = download_revision_raw.strip()
        else:
            download_revision = None

        expected_size_raw = raw.get("expected_size_bytes")
        if expected_size_raw is not None:
            if (
                isinstance(expected_size_raw, bool)
                or not isinstance(expected_size_raw, int)
                or expected_size_raw < 0
            ):
                raise RecipeValidationError(
                    f"{context}: 'expected_size_bytes' must be null or an integer >= 0"
                )
            expected_size_bytes: int | None = expected_size_raw
        else:
            expected_size_bytes = None

        if "capabilities" not in raw:
            raise RecipeValidationError(f"{context}: missing required field 'capabilities'")
        capabilities = _validate_capabilities(raw["capabilities"], task=task, context=context)

        disclosure_requirements = _require_str_tuple(
            raw, "disclosure_requirements", context=context
        )

        notes_raw = raw.get("notes", "")
        if not isinstance(notes_raw, str):
            raise RecipeValidationError(f"{context}: 'notes' must be a string")

        return ModelRecipe(
            id=recipe_id,
            display_name=display_name,
            task=task,
            default_tier=default_tier,
            upstream_project=upstream_project,
            upstream_repo=upstream_repo,
            model_identifier=model_identifier,
            license_id=license_id,
            license_url=license_url,
            commercial_allowed=commercial_allowed,
            recommended_dtype=recommended_dtype,
            recommended_runtime=recommended_runtime,
            vram_estimate_gb=vram_estimate_gb,
            requires_remote_code=requires_remote_code,
            requires_auth=requires_auth,
            download_revision=download_revision,
            expected_size_bytes=expected_size_bytes,
            capabilities=capabilities,
            disclosure_requirements=disclosure_requirements,
            notes=notes_raw.strip(),
        )

    @classmethod
    def load_from_file(cls, path: Path | str) -> RecipeRegistry:
        """Load and validate a model recipe catalog JSON file."""
        file_path = Path(path).expanduser()
        payload = _load_json_file(file_path, label="model recipes")

        if isinstance(payload, dict):
            entries = payload.get("models")
            if not isinstance(entries, list):
                raise RecipeValidationError(
                    f"Model recipes file {file_path} must contain a top-level 'models' list"
                )
        elif isinstance(payload, list):
            entries = payload
        else:
            raise RecipeValidationError(
                f"Model recipes file {file_path} must be a JSON object or list"
            )

        validated = [cls.validate_recipe_dict(entry) for entry in entries]
        return cls(validated)

    @classmethod
    def load_default(cls) -> RecipeRegistry:
        """Load the default repository recipe catalog (`recipes/models.json`)."""
        return cls.load_from_file(default_recipes_dir() / "models.json")

    def list_recipes(
        self,
        task: ModelTask | str | None = None,
        tier: ModelTier | str | None = None,
    ) -> tuple[ModelRecipe, ...]:
        """Return validated recipes filtered optionally by task and/or tier."""
        task_filter: ModelTask | None = None
        if task is not None:
            try:
                task_filter = task if isinstance(task, ModelTask) else ModelTask(task)
            except ValueError as exc:
                raise RecipeValidationError(f"Invalid model task filter: {task!r}") from exc

        tier_filter: ModelTier | None = None
        if tier is not None and tier != "all":
            try:
                tier_filter = tier if isinstance(tier, ModelTier) else ModelTier(tier)
            except ValueError as exc:
                raise RecipeValidationError(f"Invalid model tier filter: {tier!r}") from exc

        results: list[ModelRecipe] = []
        for recipe in self._recipes:
            if task_filter is not None and recipe.task != task_filter:
                continue
            if tier_filter is not None and recipe.default_tier != tier_filter:
                continue
            results.append(recipe)
        return tuple(results)

    def get(self, recipe_id: str) -> ModelRecipe:
        """Return a recipe by exact ID or raise KeyError if unknown."""
        try:
            return self._by_id[recipe_id]
        except KeyError as exc:
            raise KeyError(f"Unknown model recipe id: {recipe_id!r}") from exc


def load_archetypes(path: Path | str | None = None) -> tuple[VoiceArchetype, ...]:
    """Load and validate original fantasy voice archetypes from JSON."""
    file_path = (
        Path(path).expanduser()
        if path is not None
        else default_recipes_dir() / "archetypes.json"
    )
    payload = _load_json_file(file_path, label="archetypes")

    if isinstance(payload, dict):
        entries = payload.get("archetypes")
        if not isinstance(entries, list):
            raise RecipeValidationError(
                f"Archetypes file {file_path} must contain a top-level 'archetypes' list"
            )
    elif isinstance(payload, list):
        entries = payload
    else:
        raise RecipeValidationError(
            f"Archetypes file {file_path} must be a JSON object or list"
        )

    archetypes: list[VoiceArchetype] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise RecipeValidationError(f"archetypes[{idx}] must be a JSON object")
        context = f"archetypes[{entry.get('id', idx)}]"
        archetype_id = _require_non_empty_str(entry, "id", context=context)
        if not _RECIPE_ID_RE.match(archetype_id):
            raise RecipeValidationError(
                f"{context}: invalid archetype id {archetype_id!r}"
            )
        if archetype_id in seen_ids:
            raise RecipeValidationError(f"Duplicate archetype id: {archetype_id!r}")
        seen_ids.add(archetype_id)

        priority_raw = entry.get("priority", 100)
        if isinstance(priority_raw, bool) or not isinstance(priority_raw, int):
            raise RecipeValidationError(f"{context}: 'priority' must be an integer")

        archetypes.append(
            VoiceArchetype(
                id=archetype_id,
                display_name=_require_non_empty_str(entry, "display_name", context=context),
                race=_require_non_empty_str(entry, "race", context=context),
                sex=_require_non_empty_str(entry, "sex", context=context),
                age_band=_require_non_empty_str(entry, "age_band", context=context),
                role=_require_non_empty_str(entry, "role", context=context),
                pitch=_require_non_empty_str(entry, "pitch", context=context),
                texture=_require_non_empty_str(entry, "texture", context=context),
                pace=_require_non_empty_str(entry, "pace", context=context),
                accent_family=_require_non_empty_str(entry, "accent_family", context=context),
                design_prompt=_require_non_empty_str(entry, "design_prompt", context=context),
                priority=priority_raw,
            )
        )

    return tuple(archetypes)


def load_pronunciations(path: Path | str | None = None) -> tuple[dict[str, Any], ...]:
    """Load and validate redistributable pronunciation dictionary entries from JSON."""
    file_path = (
        Path(path).expanduser()
        if path is not None
        else default_recipes_dir() / "sample_pronunciations.json"
    )
    payload = _load_json_file(file_path, label="pronunciations")

    if isinstance(payload, dict):
        entries = payload.get("entries", payload.get("pronunciations"))
        if not isinstance(entries, list):
            raise RecipeValidationError(
                f"Pronunciations file {file_path} must contain an 'entries' or "
                "'pronunciations' list"
            )
    elif isinstance(payload, list):
        entries = payload
    else:
        raise RecipeValidationError(
            f"Pronunciations file {file_path} must be a JSON object or list"
        )

    normalized: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise RecipeValidationError(f"pronunciations[{idx}] must be a JSON object")
        context = f"pronunciations[{idx}]"
        term = _require_non_empty_str(entry, "term", context=context)

        replacement = entry.get("replacement")
        spoken_form = entry.get("spoken_form")
        ipa = entry.get("ipa")
        target = next(
            (
                val.strip()
                for val in (replacement, spoken_form, ipa)
                if isinstance(val, str) and val.strip()
            ),
            None,
        )
        if target is None:
            raise RecipeValidationError(
                f"{context}: must provide a non-empty 'replacement', 'spoken_form', or 'ipa'"
            )

        locale_raw = entry.get("locale", "enUS")
        if not isinstance(locale_raw, str) or not locale_raw.strip():
            raise RecipeValidationError(f"{context}: 'locale' must be a non-empty string")
        locale = locale_raw.strip()

        case_sensitive = entry.get("case_sensitive", False)
        if not isinstance(case_sensitive, bool):
            raise RecipeValidationError(f"{context}: 'case_sensitive' must be a boolean")

        whole_word = entry.get("whole_word", True)
        if not isinstance(whole_word, bool):
            raise RecipeValidationError(f"{context}: 'whole_word' must be a boolean")

        notes = entry.get("notes", "")
        if not isinstance(notes, str):
            raise RecipeValidationError(f"{context}: 'notes' must be a string")

        dedupe_key = (term if case_sensitive else term.lower(), locale)
        if dedupe_key in seen_keys:
            raise RecipeValidationError(
                f"Duplicate pronunciation entry for term {term!r} (locale {locale!r})"
            )
        seen_keys.add(dedupe_key)

        record: dict[str, Any] = {
            "term": term,
            "replacement": target,
            "locale": locale,
            "case_sensitive": case_sensitive,
            "whole_word": whole_word,
            "notes": notes.strip(),
        }
        if isinstance(ipa, str) and ipa.strip():
            record["ipa"] = ipa.strip()
        normalized.append(record)

    return tuple(normalized)
