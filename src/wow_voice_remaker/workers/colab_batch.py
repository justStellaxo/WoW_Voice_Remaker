"""Opt-in single-file remote GPU batch runner generator and lossless result.zip ingester.

Generates one self-contained, portable UTF-8 Python runner script (<= 950 KB) with a
zlib+base64 compressed versioned JSON payload, periodic JSONL heartbeats, one child
process per model stage with GPU memory telemetry, lossless FLAC packaging, and atomic
`result.zip` output.
Ingests verified `result.zip` archives safely back into SQLite and `ArtifactStore` with
partial-resume cache deduplication.
"""

from __future__ import annotations

import ast
import base64
import inspect
import os
import re
import subprocess
import tempfile
import textwrap
import uuid
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.mastering import FFmpegTools, decode_to_wav, probe_audio
from wow_voice_remaker.audio.worker_wav import to_pcm16
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    DeliveryPlan,
    JobState,
    QCStatus,
    RemakerError,
    SecurityError,
    canonical_json,
    sha256_bytes,
    sha256_file,
    strict_json_loads,
    strict_json_object,
    utc_now_iso,
    validate_seed,
)
from wow_voice_remaker.queue.cache_key import normalize_generation_params
from wow_voice_remaker.security.archives import extract_zip_safely
from wow_voice_remaker.security.paths import portable_name
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.delivery import SELECTED_ANCHOR_JOIN, anchored_delivery
from wow_voice_remaker.voices.registry import voice_is_eligible
from wow_voice_remaker.workers.generation import set_seed
from wow_voice_remaker.workers.real_worker_templates.faster_whisper_asr import whisper_audio_input
from wow_voice_remaker.workers.real_worker_templates.ming_runtime import MingRuntime

BATCH_SCHEMA_VERSION: int = 1
DEFAULT_PROJECT_SLUG: str = "wowvoice"
DEFAULT_MAX_SCRIPT_BYTES: int = 950_000
DEFAULT_MAX_ZIP_BYTES: int = 62_914_560  # 60 MiB
DEFAULT_MAX_REFERENCE_BYTES: int = 560_000  # About 750 KB of the script once encoded
DEFAULT_TIME_BUDGET_S: int = 900
DEFAULT_SAVE_MARGIN_S: int = 120
DEFAULT_HEARTBEAT_INTERVAL_S: int = 60
DEFAULT_ASR_MODEL: str = "dropbox-dash/faster-whisper-large-v3-turbo"
RESULT_JSON_MARKER: str = "RESULT_JSON"

SUPPORTED_BATCH_TASKS: tuple[str, ...] = (
    "tts_render_batch",
    "voice_design_batch",
)
_BATCH_MODELS = {
    "qwen3-tts-1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    "voxcpm2": "openbmb/VoxCPM2",
    "ming-3.0-tts-0.5b": "inclusionAI/Ming-3.0-tts-0.5B",
    "ming-3.0-tts-tiny": "inclusionAI/Ming-3.0-tts-tiny",
    "synthetic": "synthetic-dry-run-v1",
}
SUPPORTED_BATCH_ENGINES = tuple(_BATCH_MODELS)
SUPPORTED_AUDIO_CODECS: tuple[str, ...] = ("flac", "wav")
VALID_RESULT_STATUSES: frozenset[str] = frozenset({"ok", "partial", "error", "cancelled"})

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class BatchIngestError(RemakerError):
    """Invalid, incomplete, or mismatched remote batch result archive."""


class BatchIntegrityError(BatchIngestError, SecurityError):
    """SHA-256 checksum, path, or cache-key integrity failure while ingesting result.zip."""


def _validate_safe_id(value: str, field_name: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    if not portable_name(cleaned) or not _SAFE_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Unsafe or empty {field_name}: {value!r}")
    return cleaned


def _checked_hints(hints: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(hints, Mapping) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in hints.items()
    ):
        raise ValueError("archetype_hints must map strings to strings")
    return dict(hints)


@dataclass(frozen=True, slots=True)
class BatchVoiceDesignItem:
    """Voice design definition included in a remote GPU batch request."""

    voice_profile_id: str
    description: str
    audition_text: str
    locale: str = "enUS"
    seed: int = 0
    archetype_hints: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "voice_profile_id",
            _validate_safe_id(self.voice_profile_id, "voice_profile_id"),
        )
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("BatchVoiceDesignItem.description must be non-empty")
        if not isinstance(self.audition_text, str) or not self.audition_text.strip():
            raise ValueError("BatchVoiceDesignItem.audition_text must be non-empty")
        if not isinstance(self.locale, str) or not self.locale.strip():
            raise ValueError("BatchVoiceDesignItem.locale must be non-empty")
        validate_seed(self.seed)
        object.__setattr__(self, "archetype_hints", _checked_hints(self.archetype_hints))

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_profile_id": self.voice_profile_id,
            "description": self.description,
            "audition_text": self.audition_text,
            "locale": self.locale,
            "seed": self.seed,
            "archetype_hints": dict(self.archetype_hints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchVoiceDesignItem:
        return cls(
            voice_profile_id=data["voice_profile_id"],
            description=data["description"],
            audition_text=data["audition_text"],
            locale=data.get("locale", "enUS"),
            seed=data.get("seed", 0),
            archetype_hints=data.get("archetype_hints", {}),
        )


@dataclass(frozen=True, slots=True)
class BatchRenderItem:
    """Single utterance render job exported into a remote GPU batch payload."""

    job_id: str
    utterance_id: str
    cache_key: str
    text: str
    locale: str = "enUS"
    voice_profile_id: str = ""
    delivery: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    archetype_hints: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_id", _validate_safe_id(self.job_id, "job_id"))
        if self.voice_profile_id != "":
            object.__setattr__(
                self, "voice_profile_id",
                _validate_safe_id(self.voice_profile_id, "voice_profile_id"),
            )
        if not isinstance(self.utterance_id, str) or not self.utterance_id.strip():
            raise ValueError("BatchRenderItem.utterance_id must be non-empty")
        if not isinstance(self.cache_key, str) or not self.cache_key.strip():
            raise ValueError("BatchRenderItem.cache_key must be non-empty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("BatchRenderItem.text must be non-empty")
        if not isinstance(self.locale, str) or not self.locale.strip():
            raise ValueError("BatchRenderItem.locale must be non-empty")
        validate_seed(self.seed)
        object.__setattr__(self, "archetype_hints", _checked_hints(self.archetype_hints))
        DeliveryPlan.from_dict(self.delivery)
        object.__setattr__(self, "delivery", dict(self.delivery))

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "utterance_id": self.utterance_id,
            "cache_key": self.cache_key,
            "text": self.text,
            "locale": self.locale,
            "voice_profile_id": self.voice_profile_id,
            "delivery": dict(self.delivery),
            "seed": self.seed,
            "archetype_hints": dict(self.archetype_hints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchRenderItem:
        return cls(
            job_id=data["job_id"],
            utterance_id=data["utterance_id"],
            cache_key=data["cache_key"],
            text=data["text"],
            locale=data.get("locale", "enUS"),
            voice_profile_id=data.get("voice_profile_id", ""),
            delivery=data.get("delivery", {}),
            seed=data.get("seed", 0),
            archetype_hints=data.get("archetype_hints", {}),
        )


@dataclass(frozen=True, slots=True)
class BatchVoiceReference:
    """Recording of a generated voice, sent once for all lines of that voice."""

    voice_profile_id: str
    transcript: str
    audio: bytes = field(repr=False)

    def __post_init__(self) -> None:
        _validate_safe_id(self.voice_profile_id, "voice_profile_id")
        if not isinstance(self.transcript, str) or not self.transcript.strip():
            raise ValueError("A batch voice reference needs its exact transcript")
        if not isinstance(self.audio, bytes) or not self.audio:
            raise ValueError("A batch voice reference needs audio")

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_profile_id": self.voice_profile_id,
            "transcript": self.transcript,
            "audio_b64": base64.b64encode(self.audio).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchVoiceReference:
        return cls(
            voice_profile_id=data["voice_profile_id"],
            transcript=data["transcript"],
            audio=base64.b64decode(data["audio_b64"], validate=True),
        )


@dataclass(frozen=True, slots=True)
class BatchRequest:
    """Versioned v1 remote GPU batch request contract."""

    request_id: str
    task: str = "tts_render_batch"
    engine_id: str = "qwen3-tts-1.7b"
    items: tuple[BatchRenderItem, ...] = ()
    voice_designs: tuple[BatchVoiceDesignItem, ...] = ()
    voice_references: tuple[BatchVoiceReference, ...] = ()
    project: str = DEFAULT_PROJECT_SLUG
    version: int = BATCH_SCHEMA_VERSION
    audio_codec: str = "flac"
    max_zip_bytes: int = DEFAULT_MAX_ZIP_BYTES
    time_budget_s: int = DEFAULT_TIME_BUDGET_S
    save_margin_s: int = DEFAULT_SAVE_MARGIN_S
    run_asr_check: bool = False
    asr_model: str = DEFAULT_ASR_MODEL
    heartbeat_interval_s: int = DEFAULT_HEARTBEAT_INTERVAL_S
    model_revision: str | None = None

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != BATCH_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported batch schema version {self.version}; expected {BATCH_SCHEMA_VERSION}"
            )
        object.__setattr__(self, "request_id", _validate_safe_id(self.request_id, "request_id"))
        if not isinstance(self.project, str) or not self.project.strip():
            raise ValueError("BatchRequest.project must be non-empty")
        if self.task not in SUPPORTED_BATCH_TASKS:
            raise ValueError(
                f"Unsupported batch task {self.task!r}; expected one of {SUPPORTED_BATCH_TASKS}"
            )
        if self.engine_id not in SUPPORTED_BATCH_ENGINES:
            raise ValueError(
                f"Unsupported engine_id {self.engine_id!r}; "
                f"expected one of {SUPPORTED_BATCH_ENGINES}"
            )
        if self.audio_codec not in SUPPORTED_AUDIO_CODECS:
            raise ValueError(
                f"Unsupported audio_codec {self.audio_codec!r}; "
                f"expected one of {SUPPORTED_AUDIO_CODECS}"
            )
        if not isinstance(self.run_asr_check, bool):
            raise ValueError("run_asr_check must be a boolean")
        if not isinstance(self.asr_model, str) or not self.asr_model.strip():
            raise ValueError("asr_model must be non-empty text")
        revision = _BATCH_MODELS[self.engine_id]
        if self.task == "voice_design_batch" and self.engine_id == "qwen3-tts-1.7b":
            revision = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        if self.model_revision is not None and self.model_revision != revision:
            raise ValueError("The batch runner cannot load the requested model revision")
        object.__setattr__(self, "model_revision", revision)
        for setting in ("max_zip_bytes", "time_budget_s", "save_margin_s", "heartbeat_interval_s"):
            if type(getattr(self, setting)) is not int:
                raise ValueError(f"{setting} must be an integer")
        if self.max_zip_bytes < 1024:
            raise ValueError(f"max_zip_bytes must be >= 1024, got {self.max_zip_bytes}")
        if self.time_budget_s < 1:
            raise ValueError(f"time_budget_s must be >= 1, got {self.time_budget_s}")
        if self.save_margin_s < 0:
            raise ValueError(f"save_margin_s must be >= 0, got {self.save_margin_s}")
        if self.heartbeat_interval_s < 1 or self.heartbeat_interval_s > 60:
            raise ValueError(
                f"heartbeat_interval_s must be in [1, 60], got {self.heartbeat_interval_s}"
            )
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "voice_designs", tuple(self.voice_designs))
        object.__setattr__(self, "voice_references", tuple(self.voice_references))
        if len({item.job_id.lower() for item in self.items}) != len(self.items):
            raise ValueError("Duplicate batch job ID")
        voices = [*self.voice_designs, *self.voice_references]
        if len({voice.voice_profile_id.lower() for voice in voices}) != len(voices):
            raise ValueError("Duplicate batch voice profile ID")

    def to_payload(self) -> dict[str, Any]:
        """Serialize to the canonical versioned JSON request payload."""
        input_obj: dict[str, Any] = {
            "items": [item.to_dict() for item in self.items],
            "voice_designs": [vd.to_dict() for vd in self.voice_designs],
            "voice_references": [ref.to_dict() for ref in self.voice_references],
            "audio_codec": self.audio_codec,
            "max_zip_bytes": int(self.max_zip_bytes),
            "time_budget_s": int(self.time_budget_s),
            "save_margin_s": int(self.save_margin_s),
            "run_asr_check": bool(self.run_asr_check),
            "asr_model": self.asr_model,
            "heartbeat_interval_s": int(self.heartbeat_interval_s),
        }
        if self.model_revision:
            input_obj["model_revision"] = self.model_revision
        return {
            "version": self.version,
            "project": self.project,
            "request_id": self.request_id,
            "task": self.task,
            "engine_id": self.engine_id,
            "input": input_obj,
        }

    @classmethod
    def from_payload(cls, data: Mapping[str, Any]) -> BatchRequest:
        inp = data.get("input")
        if not isinstance(inp, Mapping):
            raise ValueError("Batch request payload missing object 'input'")
        items = tuple(BatchRenderItem.from_dict(x) for x in inp.get("items", ()))
        designs = tuple(BatchVoiceDesignItem.from_dict(x) for x in inp.get("voice_designs", ()))
        references = tuple(
            BatchVoiceReference.from_dict(x) for x in inp.get("voice_references", ())
        )
        return cls(
            version=data.get("version"),
            project=data.get("project"),
            request_id=data["request_id"],
            task=str(data["task"]),
            engine_id=str(data["engine_id"]),
            items=items,
            voice_designs=designs,
            voice_references=references,
            audio_codec=str(inp.get("audio_codec", "flac")),
            max_zip_bytes=inp.get("max_zip_bytes", DEFAULT_MAX_ZIP_BYTES),
            time_budget_s=inp.get("time_budget_s", DEFAULT_TIME_BUDGET_S),
            save_margin_s=inp.get("save_margin_s", DEFAULT_SAVE_MARGIN_S),
            run_asr_check=inp.get("run_asr_check", False),
            asr_model=inp.get("asr_model", DEFAULT_ASR_MODEL),
            heartbeat_interval_s=inp.get("heartbeat_interval_s", DEFAULT_HEARTBEAT_INTERVAL_S),
            model_revision=(
                str(inp["model_revision"]) if inp.get("model_revision") is not None else None
            ),
        )


@dataclass(frozen=True, slots=True)
class GeneratedBatchScript:
    """Metadata describing a generated single-file batch runner Python script."""

    script_path: Path
    request_id: str
    engine_id: str
    task: str
    byte_size: int
    sha256: str
    item_count: int
    voice_design_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "script_path": str(self.script_path),
            "request_id": self.request_id,
            "engine_id": self.engine_id,
            "task": self.task,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "item_count": self.item_count,
            "voice_design_count": self.voice_design_count,
        }


@dataclass(frozen=True, slots=True)
class BatchIngestReport:
    """Summary returned by `ingest_batch_result_zip`."""

    request_id: str
    project: str
    status: str
    engine_id: str
    model_revision: str
    device: str
    ingested_count: int
    failed_count: int
    skipped_count: int
    pending_remaining_count: int
    artifact_ids: tuple[str, ...]
    completed_job_ids: tuple[str, ...]
    failed_job_ids: tuple[str, ...]
    telemetry: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "project": self.project,
            "status": self.status,
            "engine_id": self.engine_id,
            "model_revision": self.model_revision,
            "device": self.device,
            "ingested_count": self.ingested_count,
            "failed_count": self.failed_count,
            "skipped_count": self.skipped_count,
            "pending_remaining_count": self.pending_remaining_count,
            "artifact_ids": list(self.artifact_ids),
            "completed_job_ids": list(self.completed_job_ids),
            "failed_job_ids": list(self.failed_job_ids),
            "telemetry": dict(self.telemetry),
        }


# The standalone runner designs a fresh voice or clones the recording of a generated one.
# Recordings of people and of single deliveries stay here, and no other voice replaces them.
_BATCH_JOB_SQL = f"""
    SELECT rj.id AS job_id, rj.cache_key, rj.voice_profile_id, rj.generation_params_json,
           ur.utterance_id, ur.spoken_text, ur.delivery_plan_json, u.locale,
           va.style_params_json AS anchor_params,
           vp.design_instruction, vp.archetype_id, vp.status, vp.creation_method,
           vp.rights_status, vp.consent_notes, vp.reviewed_by, vp.approved_at,
           vp.reference_audio_sha256, vp.reusable_prompt_sha256, vp.reference_transcript
      FROM render_job rj
      JOIN current_utterance_revision ur ON ur.id = rj.utterance_revision_id
      JOIN utterance u ON u.id = ur.utterance_id AND u.project_id = rj.project_id
      JOIN voice_profile vp ON vp.id = rj.voice_profile_id AND vp.project_id = rj.project_id
      {SELECTED_ANCHOR_JOIN}
     WHERE rj.project_id = ? AND rj.state = 'pending' AND rj.lease_owner IS NULL
       AND rj.master_artifact_id IS NULL AND rj.delivery_artifact_id IS NULL
       AND rj.provider_id IN (?, ?) AND rj.model_revision = ?
       AND ur.approval_status = 'approved' AND ur.dynamic_var_status != 'excluded_dynamic'
       AND trim(ur.spoken_text) != ''
       AND vp.status = 'approved' AND vp.creation_method = 'voice_design'
       AND va.reference_audio_sha256 IS NULL AND vp.reusable_prompt_sha256 IS NULL
       AND ((vp.reference_audio_sha256 IS NULL AND trim(vp.design_instruction) != '')
            OR (vp.reference_audio_sha256 IS NOT NULL AND trim(vp.reference_transcript) != ''
                AND lower(trim(vp.rights_status)) = 'original_design'))
"""


def _batch_job_params(project_id: str, engine_id: str) -> tuple[str, ...]:
    if engine_id not in _BATCH_MODELS:
        raise ValueError(f"Unknown batch engine {engine_id!r}")
    alias = "qwen3-tts-1.7b-base" if engine_id == "qwen3-tts-1.7b" else engine_id
    return project_id, engine_id, alias, _BATCH_MODELS[engine_id]


def compress_reference(path: Path, tools: FFmpegTools | None = None) -> bytes:
    """Encode a voice recording as Opus, which keeps many voices within one script."""
    proc = subprocess.run(
        [
            *(tools or FFmpegTools()).audio_command(), "-v", "error", "-i", str(path),
            "-map", "0:a:0", "-map_metadata", "-1", "-ac", "1", "-c:a", "libopus", "-b:a", "48k",
            "-fflags", "+bitexact", "-flags:a", "+bitexact", "-f", "ogg", "pipe:1",
        ],
        stdin=subprocess.DEVNULL, capture_output=True, check=False, timeout=60,
    )
    if proc.returncode or not proc.stdout:
        raise RemakerError("Cannot compress the voice recording for a batch")
    return proc.stdout


def _portable_reference(
    db: ProjectDatabase, store: ArtifactStore, project_id: str, sha256: str,
    tools: FFmpegTools | None,
) -> bytes:
    row = db.fetchone(
        "SELECT rel_path FROM artifact WHERE project_id = ? AND kind = 'references' "
        "AND sha256 = ? ORDER BY created_at DESC LIMIT 1",
        (project_id, sha256),
    )
    if row is None or not store.verify(str(row["rel_path"]), sha256):
        raise SecurityError("Voice reference is missing or has changed")
    return compress_reference(store.resolve_path(str(row["rel_path"])), tools)


def build_batch_request_from_queue(
    db: ProjectDatabase,
    project_id: str,
    *,
    request_id: str,
    engine_id: str,
    limit: int | None = None,
    audio_codec: str = "flac",
    max_zip_bytes: int = DEFAULT_MAX_ZIP_BYTES,
    time_budget_s: int = DEFAULT_TIME_BUDGET_S,
    save_margin_s: int = DEFAULT_SAVE_MARGIN_S,
    run_asr_check: bool = False,
    project_slug: str = DEFAULT_PROJECT_SLUG,
    store: ArtifactStore | None = None,
    max_reference_bytes: int = DEFAULT_MAX_REFERENCE_BYTES,
    tools: FFmpegTools | None = None,
) -> BatchRequest:
    """Export pending SQLite `render_job` rows into a portable `BatchRequest`.

    With `store`, voices that have a generated recording are included and grouped, so that
    each recording is sent once. Voices beyond `max_reference_bytes` wait for the next batch.
    """
    order = "rj.created_at ASC, rj.id ASC"
    if store is not None:
        order = f"vp.reference_audio_sha256 IS NOT NULL, vp.slug, rj.voice_profile_id, {order}"
    sql = f"{_BATCH_JOB_SQL} ORDER BY {order}"
    params: list[Any] = list(_batch_job_params(project_id, engine_id))
    if limit is not None:
        if type(limit) is not int or limit < 0:
            raise ValueError("limit must be a non-negative integer")

    rows = db.execute(sql, params)
    items: list[BatchRenderItem] = []
    designs_by_profile: dict[str, BatchVoiceDesignItem] = {}
    references: dict[str, BatchVoiceReference] = {}
    reference_bytes = 0

    for row in rows:
        if limit is not None and len(items) >= limit:
            break
        if not row["spoken_text"].strip() or not voice_is_eligible(dict(row)):
            continue
        gen_params = normalize_generation_params(strict_json_object(row["generation_params_json"]))
        delivery = DeliveryPlan.from_dict(strict_json_object(row["delivery_plan_json"]))
        anchor = row["anchor_params"]
        plan = anchored_delivery(delivery, strict_json_object(anchor) if anchor is not None else {})
        vp_id = str(row["voice_profile_id"])
        if row["reference_audio_sha256"]:
            if store is None:
                continue
            if vp_id not in references:
                audio = _portable_reference(
                    db, store, project_id, str(row["reference_audio_sha256"]), tools
                )
                if references and reference_bytes + len(audio) > max_reference_bytes:
                    break
                reference_bytes += len(audio)
                references[vp_id] = BatchVoiceReference(
                    vp_id, str(row["reference_transcript"]), audio
                )
        locale = str(row["locale"])
        hints: dict[str, str] = {}
        if row["archetype_id"]:
            hints["archetype_id"] = str(row["archetype_id"])

        items.append(
            BatchRenderItem(
                job_id=str(row["job_id"]),
                utterance_id=str(row["utterance_id"]),
                cache_key=str(row["cache_key"]),
                text=str(row["spoken_text"]),
                locale=locale,
                voice_profile_id=vp_id,
                delivery=plan.to_dict(),
                seed=gen_params.get("seed", 0),
                archetype_hints=hints,
            )
        )

        design_inst = str(row["design_instruction"] or "").strip()
        if design_inst and vp_id not in references and vp_id not in designs_by_profile:
            designs_by_profile[vp_id] = BatchVoiceDesignItem(
                voice_profile_id=vp_id,
                description=design_inst,
                audition_text=(
                    "Stand firm, traveler. Dark tidings gather beyond the eastern ridge."
                ),
                locale=locale,
                seed=101,
                archetype_hints=hints,
            )

    return BatchRequest(
        request_id=request_id,
        task="tts_render_batch",
        engine_id=engine_id,
        model_revision=_BATCH_MODELS[engine_id],
        items=tuple(items),
        voice_designs=tuple(designs_by_profile.values()),
        voice_references=tuple(references.values()),
        project=project_slug,
        audio_codec=audio_codec,
        max_zip_bytes=max_zip_bytes,
        time_budget_s=time_budget_s,
        save_margin_s=save_margin_s,
        run_asr_check=run_asr_check,
    )


def parse_result_json_marker(stdout_text: str) -> dict[str, Any]:
    """Extract and parse the final `RESULT_JSON <json>` line from batch runner stdout."""
    prefix = f"{RESULT_JSON_MARKER} "
    found: str | None = None
    for line in stdout_text.splitlines():
        if line.startswith(prefix):
            found = line[len(prefix) :].strip()
    if found is None:
        raise BatchIngestError(f"Missing {RESULT_JSON_MARKER} marker line in runner stdout")
    try:
        parsed = strict_json_loads(found)
    except (ValueError, RecursionError) as exc:
        raise BatchIngestError(f"Invalid JSON in {RESULT_JSON_MARKER} line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BatchIngestError(f"{RESULT_JSON_MARKER} payload must be a JSON object")
    return parsed


# ---------------------------------------------------------------------------
# Self-contained remote GPU batch runner script template
# ---------------------------------------------------------------------------

_BATCH_RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""Self-contained portable GPU TTS batch runner (schema v1).

Auto-generated by WOW Voice Remaker. Executes either real GPU TTS inference
(Qwen3-TTS, VoxCPM2, Ming-3.0-tts) or `--dry-run-synthetic` CPU verification,
emits periodic JSONL heartbeats, encodes lossless FLAC/WAV into an atomic
result.zip, and prints a final `RESULT_JSON <summary>` line.

Each model runs in its own child process (`--run-stage DIR`). The process exit
returns its GPU memory whatever Python, the allocator or a library still holds.
A stage reads `stage.json` and appends one JSON event per finished step to
`events.jsonl`, so completed clips survive a crash or a forced stop.
"""

from __future__ import annotations

import argparse
import array
import base64
import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import wave
import zipfile
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PAYLOAD_ZLIB_B64 = """
__PAYLOAD_ZLIB_B64__
"""

# This program without a payload. Stages start from it because a notebook kernel
# can execute the submitted source without storing it in a file.
RUNNER_ZLIB_B64 = """
__RUNNER_ZLIB_B64__
"""

RESULT_MARKER = "RESULT_JSON"
RELEASE_TOLERANCE_MB = 64
RELEASE_WAIT_S = 5.0
MIN_GRACE_S = 5.0
DEFAULT_OUTPUT_ZIP = "/content/result.zip"

_LOCALE_TO_QWEN = {
    "enus": "English",
    "engb": "English",
    "en": "English",
    "zhcn": "Chinese",
    "zhtw": "Chinese",
    "zh": "Chinese",
    "dede": "German",
    "de": "German",
    "frfr": "French",
    "fr": "French",
    "eses": "Spanish",
    "esmx": "Spanish",
    "es": "Spanish",
    "itit": "Italian",
    "it": "Italian",
    "ptbr": "Portuguese",
    "pt": "Portuguese",
    "ruru": "Russian",
    "ru": "Russian",
    "kokr": "Korean",
    "ko": "Korean",
    "jajp": "Japanese",
    "ja": "Japanese",
}

_PRINT_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_payload() -> dict[str, Any]:
    compact = "".join(PAYLOAD_ZLIB_B64.split())
    raw = zlib.decompress(base64.b64decode(compact))
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Embedded batch payload must decode to a JSON object")
    return obj


def query_nvidia_smi() -> tuple[str | None, int, int]:
    """Return (gpu_name, vram_used_mb, vram_free_mb) from nvidia-smi, if present."""
    binary = shutil.which("nvidia-smi")
    if not binary:
        return (None, 0, 0)
    try:
        proc = subprocess.run(
            [
                binary,
                "--query-gpu=name,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (None, 0, 0)
    if proc.returncode != 0:
        return (None, 0, 0)
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                return (parts[0] or None, int(float(parts[1])), int(float(parts[2])))
            except ValueError:
                continue
    return (None, 0, 0)


def gpu_used_mb() -> int | None:
    """Memory in use on the card, or None when nvidia-smi gave no reading."""
    name, used, _free = query_nvidia_smi()
    return used if name else None


def memory_snapshot() -> dict[str, int | None]:
    """Separate live tensors, the allocator cache and everything else on the card."""
    snapshot: dict[str, int | None] = {"used": gpu_used_mb()}
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    for key, reader in (
        ("torch_allocated", "memory_allocated"),
        ("torch_reserved", "memory_reserved"),
        ("torch_peak_allocated", "max_memory_allocated"),
        ("torch_peak_reserved", "max_memory_reserved"),
    ):
        try:
            snapshot[key] = int(getattr(cuda, reader)() // (1024 * 1024))
        except Exception:
            snapshot[key] = None
    return snapshot


def cleanup_gpu_memory() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return
    try:
        if cuda_mod.is_available():
            cuda_mod.empty_cache()
            if hasattr(cuda_mod, "ipc_collect"):
                cuda_mod.ipc_collect()
    except Exception:
        pass


def is_cuda_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name:
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("cuda out of memory", "out of memory", "cublas_status_alloc_failed")
    )


__SET_SEED__

def map_qwen_lang(locale: str) -> str:
    cleaned = locale.strip().replace("-", "").replace("_", "").lower()
    return _LOCALE_TO_QWEN.get(cleaned) or _LOCALE_TO_QWEN.get(cleaned[:2], "Auto")


__MING_RUNTIME__

def require_cuda() -> Any:
    """Only an explicitly selected synthetic run may execute on the CPU."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("The GPU batch runner requires PyTorch with CUDA") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --dry-run-synthetic for CPU verification.")
    return torch


def qwen_cuda_dtype(torch: Any) -> Any:
    # Turing GPUs can emulate BF16 storage but lack native BF16 arithmetic.
    # Keep the exponent range for both checkpoints on those cards.
    major, _minor = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float32


def ensure_packages(specs: list[tuple[str, str]]) -> None:
    missing: list[str] = []
    for mod_name, pip_pkg in specs:
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pip_pkg)
    if missing:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            stdin=subprocess.DEVNULL,
            check=True,
        )


def needs_cublas_12() -> bool:
    """CTranslate2 opens cuBLAS by name and does not install or declare it."""
    package = Path(importlib.util.find_spec("ctranslate2").origin).parent
    libraries = package.with_name("ctranslate2.libs").glob("libctranslate2*")
    return any(b"libcublas.so.12" in library.read_bytes() for library in libraries)


def provide_cublas_12(folder: Path) -> None:
    """Load cuBLAS 12 for CTranslate2 where the image only ships CUDA 13."""
    try:
        ctypes.CDLL("libcublas.so.12")
        return
    except OSError:
        pass
    # Kept apart so that it cannot overwrite files of the installed CUDA 13 wheels.
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q", "--target", str(folder),
            "nvidia-cublas-cu12==12.9.3.13", "nvidia-cuda-nvrtc-cu12==12.9.86",
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    # CTranslate2 and cuBLAS open these by name and find the copies loaded here.
    for package, library in (
        ("cuda_nvrtc", "libnvrtc.so.12"),
        ("cublas", "libcublasLt.so.12"),
        ("cublas", "libcublas.so.12"),
    ):
        ctypes.CDLL(str(folder / "nvidia" / package / "lib" / library))


__PCM_CONVERSION__

def write_wav_pcm16(path: Path, samples: Any, sample_rate_hz: int) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = to_pcm16(samples)
    if sys.byteorder == "big":
        pcm = array.array("h", pcm)
        pcm.byteswap()
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate_hz))
        wav.writeframes(pcm.tobytes())
    return int(round((len(pcm) / float(sample_rate_hz)) * 1000.0))


def encode_audio_from_wav(wav_path: Path, out_path: Path, codec: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if codec == "wav":
        shutil.copyfile(wav_path, out_path)
        return
    if codec != "flac":
        raise ValueError(f"Unsupported audio_codec: {codec!r}")

    if importlib.util.find_spec("soundfile") is not None:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(str(wav_path), dtype="int16")
        sf.write(str(out_path), data, sr, format="FLAC", subtype="PCM_16")
        return

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Neither soundfile nor ffmpeg is available for FLAC encoding")
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "flac",
            str(out_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"FFmpeg FLAC encode failed: {proc.stderr.strip()}")


def unpack_reference(voice: dict[str, Any], folder: Path) -> Path:
    """Decode the recording of a voice to the WAV format that every engine reads."""
    path = folder / f"{voice['voice_profile_id']}.wav"
    proc = subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg", "-y", "-v", "error", "-i", "pipe:0",
            "-ac", "1", "-c:a", "pcm_s16le", str(path),
        ],
        input=base64.b64decode(voice["audio_b64"]), capture_output=True, check=False,
    )
    if proc.returncode != 0 or not path.is_file():
        raise RuntimeError("Cannot decode a voice reference")
    return path


def synthesize_synthetic_pcm(
    text: str,
    voice_key: str,
    seed: int,
    sample_rate_hz: int = 24000,
) -> array.array:
    """Deterministic pure-Python speech-like PCM16 waveform for dry-run verification."""
    digest = hashlib.sha256(f"{voice_key}|{seed}|{text}".encode()).digest()
    f0 = 110.0 + (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF) * 140.0
    clean = " ".join(text.split())
    dur_s = max(0.45, min(6.0, len(clean) / 16.0))
    n_samples = int(round(dur_s * sample_rate_hz))
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / sample_rate_hz
    pcm = array.array("h", [0]) * n_samples
    for i in range(n_samples):
        t = i * inv_sr
        env = 0.65 + 0.35 * math.sin(two_pi * 4.8 * t)
        if t < 0.02:
            env *= t / 0.02
        elif t > dur_s - 0.02:
            env *= max(0.0, (dur_s - t) / 0.02)
        val = (
            0.70 * math.sin(two_pi * f0 * t)
            + 0.22 * math.sin(two_pi * 2.0 * f0 * t)
            + 0.08 * math.sin(two_pi * 3.0 * f0 * t)
        )
        pcm[i] = max(-32768, min(32767, int(round(val * env * 14500.0))))
    return pcm


class HeartbeatEmitter:
    """Emits compact JSONL heartbeats periodically (<= 60s) and on stage transitions."""

    def __init__(
        self, interval_s: float, started_at: float, project: str, request_id: str
    ) -> None:
        self.project = project
        self.request_id = request_id
        self.interval_s = max(0.1, min(60.0, float(interval_s)))
        self.started_at = started_at
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "init"
        self._completed = 0
        self._total = 0
        self._peak_mb = 0
        self._thread = threading.Thread(
            target=self._loop, name="batch-heartbeat", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def update(
        self,
        *,
        stage: str | None = None,
        completed: int | None = None,
        total: int | None = None,
    ) -> None:
        with self._lock:
            if stage is not None:
                self._stage = stage
            if completed is not None:
                self._completed = completed
            if total is not None:
                self._total = total

    def emit(self, stage: str | None = None) -> None:
        with self._lock:
            if stage is not None:
                self._stage = stage
            cur_stage = self._stage
            completed = self._completed
            total = self._total
        vram_used = gpu_used_mb() or 0
        with self._lock:
            self._peak_mb = max(self._peak_mb, vram_used)
        line = json.dumps(
            {
                "event": "heartbeat",
                "project": self.project,
                "request_id": self.request_id,
                "ts": utc_now(),
                "elapsed_s": round(time.monotonic() - self.started_at, 2),
                "stage": cur_stage,
                "completed": completed,
                "total": total,
                "vram_used_mb": vram_used,
            },
            separators=(",", ":"),
        )
        with _PRINT_LOCK:
            print(line, flush=True)

    def take_peak_mb(self) -> int:
        """Return the highest reading since the previous call."""
        with self._lock:
            peak, self._peak_mb = self._peak_mb, 0
        return peak

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.emit()


__WHISPER_INPUT__


def stage_error_code(exc: BaseException) -> str:
    if is_cuda_oom(exc):
        return "E_CUDA_OOM"
    return str(getattr(exc, "batch_code", "E_STAGE_FAILED"))


def log_item_error(step: str, item_id: str, exc: BaseException) -> None:
    """Keep the cause in the console log. The archive only carries error codes."""
    detail = " ".join(str(exc).split())[:300]
    print(f"{step} failed for {item_id}: {type(exc).__name__}: {detail}", flush=True)


class StageJournal:
    """Stage side of the event file read by the parent process."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def write(self, event: str, **data: Any) -> None:
        line = json.dumps({"event": event, **data}, separators=(",", ":"))
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")

    def memory(self, point: str) -> None:
        self.write("memory", point=point, **memory_snapshot())


class SyntheticEngine:
    def __init__(self, spec: dict[str, Any]) -> None:
        pass

    def prepare(self, references: dict[str, list[str]]) -> None:
        pass

    def design(self, voice: dict[str, Any]) -> tuple[Any, int]:
        seed = int(voice.get("seed", 0))
        text, voice_id = str(voice["audition_text"]), str(voice["voice_profile_id"])
        return synthesize_synthetic_pcm(text, voice_id, seed, 24000), 24000

    def speak(self, item: dict[str, Any], reference: list[str] | None) -> tuple[Any, int]:
        voice = str(item.get("voice_profile_id", "")) or str(item["job_id"])
        seed = int(item.get("seed", 0))
        return synthesize_synthetic_pcm(str(item["text"]), voice, seed, 24000), 24000


class QwenEngine:
    """VoiceDesign and Base are separate checkpoints and never share a process."""

    def __init__(self, spec: dict[str, Any]) -> None:
        import torch
        from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

        dtype = qwen_cuda_dtype(torch)
        print(f"Qwen CUDA precision: {dtype}", flush=True)
        variant = "VoiceDesign" if spec["stage"] == "voice_design" else "Base"
        self.model = Qwen3TTSModel.from_pretrained(
            f"Qwen/Qwen3-TTS-12Hz-1.7B-{variant}", device_map="cuda:0", dtype=dtype,
        )
        self.prompts: dict[str, Any] = {}

    def prepare(self, references: dict[str, list[str]]) -> None:
        for voice_id, (path, text) in references.items():
            self.prompts[voice_id] = self.model.create_voice_clone_prompt(
                ref_audio=path, ref_text=text, x_vector_only_mode=not text.strip(),
            )

    def design(self, voice: dict[str, Any]) -> tuple[Any, int]:
        wavs, rate = self.model.generate_voice_design(
            text=str(voice["audition_text"]),
            language=map_qwen_lang(str(voice.get("locale", "enUS"))),
            instruct=str(voice["description"]),
        )
        return wavs[0], int(rate or 24000)

    def speak(self, item: dict[str, Any], reference: list[str] | None) -> tuple[Any, int]:
        args: dict[str, Any] = {
            "text": str(item["text"]),
            "language": map_qwen_lang(str(item.get("locale", "enUS"))),
        }
        voice_id = str(item.get("voice_profile_id", ""))
        if voice_id not in self.prompts:
            raise RuntimeError(f"No clone prompt for profile {voice_id!r}")
        args["voice_clone_prompt"] = self.prompts[voice_id]
        wavs, rate = self.model.generate_voice_clone(**args)
        return wavs[0], int(rate or 24000)


class VoxCPMEngine:
    def __init__(self, spec: dict[str, Any]) -> None:
        from voxcpm import VoxCPM  # type: ignore[import-not-found]

        self.model = VoxCPM.from_pretrained(
            "openbmb/VoxCPM2", device="cuda:0", load_denoiser=False,
        )
        tts_model = getattr(self.model, "tts_model", None)
        self.rate = int(getattr(tts_model, "sample_rate", 48000))

    def prepare(self, references: dict[str, list[str]]) -> None:
        pass

    def design(self, voice: dict[str, Any]) -> tuple[Any, int]:
        text = f"({voice['description']}){voice['audition_text']}"
        return self.model.generate(text=text), self.rate

    def speak(self, item: dict[str, Any], reference: list[str] | None) -> tuple[Any, int]:
        args: dict[str, Any] = {"text": str(item["text"])}
        if reference:
            path, text = reference
            args.update(prompt_wav_path=path, prompt_text=text, reference_wav_path=path)
        return self.model.generate(**args), self.rate


class MingEngine:
    # The two official reference runtimes have incompatible pinned
    # dependencies. Use the selected pre-provisioned runtime only.
    def __init__(self, spec: dict[str, Any]) -> None:
        self.model = MingRuntime(
            spec["model_revision"], device="cuda:0", tiny=spec["engine_id"] == "ming-3.0-tts-tiny"
        )

    def prepare(self, references: dict[str, list[str]]) -> None:
        pass

    def design(self, voice: dict[str, Any]) -> tuple[Any, int]:
        self.model.language(str(voice.get("locale", "enUS")))
        wav, rate = self.model.design(str(voice["audition_text"]), str(voice["description"]))
        return wav, int(rate or 44100)

    def speak(self, item: dict[str, Any], reference: list[str] | None) -> tuple[Any, int]:
        path, text = reference or (None, None)
        wav, rate = self.model.speak(
            str(item["text"]), str(item.get("locale", "enUS")),
            reference=path, transcript=text, delivery=item.get("delivery") or {},
        )
        return wav, int(rate or 44100)


_ENGINES: dict[str, tuple[Any, list[tuple[str, str]]]] = {
    "qwen3-tts-1.7b": (
        QwenEngine, [("soundfile", "soundfile"), ("qwen_tts", "qwen-tts==0.1.1")]
    ),
    "voxcpm2": (VoxCPMEngine, [("soundfile", "soundfile"), ("voxcpm", "voxcpm")]),
    "ming-3.0-tts-0.5b": (MingEngine, []),
    "ming-3.0-tts-tiny": (MingEngine, []),
}


def setup_stage(spec: dict[str, Any], journal: StageJournal) -> None:
    """Check the card, then install before any process imports the model libraries."""
    try:
        torch = require_cuda()
    except RuntimeError as exc:
        exc.batch_code = "E_CUDA_UNAVAILABLE"  # type: ignore[attr-defined]
        raise
    journal.write(
        "runtime",
        torch=str(getattr(torch, "__version__", "")),
        cuda=str(getattr(getattr(torch, "version", None), "cuda", "")),
    )
    ensure_packages(_ENGINES[spec["engine_id"]][1])


def speech_stage(spec: dict[str, Any], journal: StageJournal) -> None:
    """Design voices, render lines, or both when one model serves both tasks."""
    work_dir = Path(spec["work_dir"])
    deadline = spec["deadline"]
    designs, items = spec["voice_designs"], spec["items"]
    references: dict[str, list[str]] = dict(spec["references"])
    failed_voices = set(spec["failed_voices"])
    packed_bytes = 0

    def limited(index: int) -> bool:
        if index < spec["max_items"] and time.monotonic() < deadline:
            return False
        journal.write("limit")
        return True

    def store_clip(
        raw_wav: Path, rate: int, duration_ms: int, started: float, **identity: str
    ) -> bool:
        nonlocal packed_bytes
        rel_path = f"audio/{identity['job_id']}.{spec['audio_codec']}"
        final_audio = work_dir / rel_path
        encode_audio_from_wav(raw_wav, final_audio, spec["audio_codec"])
        size = final_audio.stat().st_size
        if packed_bytes + size > spec["max_zip_bytes"]:
            final_audio.unlink(missing_ok=True)
            journal.write("limit")
            return False
        packed_bytes += size + 256
        elapsed = time.monotonic() - started
        entry = {
            "audio_rel_path": rel_path,
            "sha256": sha256_file(final_audio),
            "sample_rate_hz": rate,
            "duration_ms": duration_ms,
            "rtf": round(elapsed / max(duration_ms / 1000.0, 0.001), 4),
            **identity,
        }
        journal.write("clip", entry=entry)
        return True

    def record_failure(step: str, item_id: str, cache_key: str, exc: Exception) -> str:
        log_item_error(step, item_id, exc)
        code = "E_CUDA_OOM" if is_cuda_oom(exc) else "E_SYNTHESIS_FAILED"
        error = {
            "job_id": item_id,
            "cache_key": cache_key,
            "code": code,
            "message": f"Remote {step} failed",
            "retryable": code == "E_CUDA_OOM",
        }
        journal.write("error", entry=error)
        return code

    if limited(0):
        return
    journal.write("progress", label=f"model_load:{spec['engine_id']}:{spec['stage']}")
    factory = SyntheticEngine if spec["dry_run"] else _ENGINES[spec["engine_id"]][0]
    engine = factory(spec)
    journal.memory("loaded")

    if designs:
        journal.write("progress", label="voice_design")
    for index, voice in enumerate(designs):
        # The item limit counts clips in the archive. References are not clips.
        if limited(0 if spec["render"] else index):
            return
        voice_id = str(voice["voice_profile_id"])
        started = time.monotonic()
        code = ""
        try:
            set_seed(int(voice.get("seed", 0)))
            wav, rate = engine.design(voice)
            ref_wav = work_dir / "refs" / f"{voice_id}.wav"
            duration_ms = write_wav_pcm16(ref_wav, wav, rate)
            if spec["render"] or spec["hand_over"]:
                references[voice_id] = [str(ref_wav), str(voice["audition_text"])]
                journal.write("reference", voice_profile_id=voice_id, clip=references[voice_id])
            elif not store_clip(
                ref_wav, rate, duration_ms, started, job_id=voice_id, utterance_id=voice_id,
                cache_key=sha256_file(ref_wav), voice_profile_id=voice_id,
            ):
                return
        except Exception as exc:
            failed_voices.add(voice_id)
            if spec["render"] or spec["hand_over"]:
                log_item_error("voice design", voice_id, exc)
                code = stage_error_code(exc)
                journal.write("voice_failed", voice_profile_id=voice_id, code=code)
            else:
                code = record_failure("voice design", voice_id, "", exc)
        # Outside the handler, whose traceback would keep the tensors alive.
        if code == "E_CUDA_OOM":
            cleanup_gpu_memory()
        journal.memory("item")

    if not items:
        return
    engine.prepare(references)
    journal.write("progress", label="synthesis")
    for index, item in enumerate(items):
        if limited(index):
            return
        job_id, cache_key = str(item["job_id"]), str(item["cache_key"])
        voice_id = str(item.get("voice_profile_id", ""))
        started = time.monotonic()
        code = ""
        try:
            if voice_id in failed_voices:
                raise RuntimeError("Its voice design failed")
            if voice_id in spec["designed_voices"] and voice_id not in references:
                # The design stage ended early. Never render with another voice.
                journal.write("limit")
                continue
            set_seed(int(item.get("seed", 0)))
            wav, rate = engine.speak(item, references.get(voice_id))
            raw_wav = work_dir / f"raw_{job_id}.wav"
            duration_ms = write_wav_pcm16(raw_wav, wav, rate)
            if not store_clip(
                raw_wav, rate, duration_ms, started, job_id=job_id,
                utterance_id=str(item["utterance_id"]), cache_key=cache_key,
                voice_profile_id=voice_id,
            ):
                return
        except Exception as exc:
            code = record_failure("synthesis", job_id, cache_key, exc)
        if code == "E_CUDA_OOM":
            cleanup_gpu_memory()
        journal.memory("item")


def asr_error_stage(exc: BaseException) -> str:
    message = str(exc).lower()
    if is_cuda_oom(exc):
        return "out_of_memory"
    if "libcu" in message or "cannot be loaded" in message:
        return "cuda_library"
    return "asr_runtime"


def transcribe_clips(
    clips: list[dict[str, Any]],
    *,
    work_dir: Path,
    model_id: str,
    deadline: float,
    record: Callable[[str, dict[str, Any]], None],
    loaded: Callable[[], None],
) -> None:
    # CTranslate2 brings its own CUDA runtime. Leaving out PyTorch keeps its
    # context and its CUDA libraries away from this process.
    ensure_packages([
        ("ctranslate2", "ctranslate2==4.9.5"), ("faster_whisper", "faster-whisper==1.2.1"),
    ])
    if needs_cublas_12():
        provide_cublas_12(work_dir / "cublas12")
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    model = WhisperModel(model_id, device="cuda", compute_type="float16")
    loaded()
    for clip in clips:
        job_id = clip["job_id"]
        if time.monotonic() >= deadline:
            record(job_id, {"skipped_budget": True})
            continue
        try:
            audio = whisper_audio_input(model, work_dir / clip["audio_rel_path"])
        except Exception as exc:
            log_item_error("audio decoding", job_id, exc)
            record(job_id, {"error": "E_ASR_FAILED", "stage": "audio_decode"})
            continue
        try:
            # The speech detector dropped a clearly spoken sentence in the T4 test.
            segments = list(model.transcribe(audio, vad_filter=False)[0])
        except Exception as exc:
            if asr_error_stage(exc) != "asr_runtime":
                raise
            log_item_error("transcription", job_id, exc)
            record(job_id, {"error": "E_ASR_FAILED", "stage": "transcribe"})
            continue
        text = " ".join(str(s.text).strip() for s in segments if str(s.text).strip())
        confs = [
            max(0.0, min(1.0, math.exp(max(-10.0, min(0.0, float(s.avg_logprob))))))
            for s in segments
        ]
        avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        record(job_id, {"text": text, "confidence": avg_conf, "model": model_id})


def asr_stage(spec: dict[str, Any], journal: StageJournal) -> None:
    def record(job_id: str, check: dict[str, Any]) -> None:
        journal.write("asr", job_id=job_id, check=check)
        if "text" in check:
            journal.memory("item")

    if spec["dry_run"]:
        for clip in spec["clips"]:
            record(clip["job_id"], {"skipped_dry_run": True})
        return
    try:
        transcribe_clips(
            spec["clips"], work_dir=Path(spec["work_dir"]), model_id=spec["asr_model"],
            deadline=spec["deadline"], record=record, loaded=lambda: journal.memory("loaded"),
        )
    except Exception as exc:
        journal.write("asr_failed", stage=asr_error_stage(exc))
        raise


_STAGES = {
    "setup": setup_stage,
    "voice_design": speech_stage,
    "synthesis": speech_stage,
    "asr": asr_stage,
}


def exit_with_parent() -> None:
    """The parent holds the other end of stdin. End of file means that it is gone."""
    while os.read(0, 64):
        pass
    os._exit(4)


def run_stage_process(stage_dir: Path) -> int:
    """Entry point of a stage child process."""
    if os.name == "posix":
        threading.Thread(target=exit_with_parent, daemon=True).start()
    spec = json.loads((stage_dir / "stage.json").read_text(encoding="utf-8"))
    spec["deadline"] = time.monotonic() + spec["remaining_s"]
    journal = StageJournal(stage_dir / "events.jsonl")
    failed = False
    try:
        _STAGES[spec["stage"]](spec, journal)
    except Exception as exc:
        failed = True
        traceback.print_exc(file=sys.stdout)
        journal.write("failed", code=stage_error_code(exc), type=type(exc).__name__)
    # Stage locals and the traceback are gone here. What remains allocated in
    # this reading would have stayed on the card in a single process.
    cleanup_gpu_memory()
    journal.memory("after_cleanup")
    journal.write("end")
    return 3 if failed else 0


def _relay_output(stream: Any) -> None:
    for line in stream:
        with _PRINT_LOCK:
            print(line, end="" if line.endswith("\n") else "\n", flush=True)


def _wait_for_release(before: int | None) -> int | None:
    """Read memory after a process ended. The driver may need a moment."""
    give_up = time.monotonic() + RELEASE_WAIT_S
    while True:
        used = gpu_used_mb()
        if (
            used is None or before is None or used <= before + RELEASE_TOLERANCE_MB
            or time.monotonic() >= give_up
        ):
            return used
        time.sleep(0.25)


def run_stage(
    spec: dict[str, Any],
    *,
    runner: Path,
    heartbeat: HeartbeatEmitter,
    soft_deadline: float,
    hard_deadline: float,
    on_event: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Run one stage in a fresh process and return its telemetry record.

    The stage stops itself at the soft deadline, after the clip in progress.
    The hard deadline ends a stage that hangs, while its clips are kept.
    """
    name = spec["stage"]
    stage_dir = Path(spec["work_dir"]) / f"stage_{name}"
    stage_dir.mkdir()
    heartbeat.emit(name)
    heartbeat.take_peak_mb()
    before = gpu_used_mb()
    started = time.monotonic()
    spec = {**spec, "remaining_s": max(0.0, soft_deadline - started)}
    (stage_dir / "stage.json").write_text(json.dumps(spec), encoding="utf-8")
    journal = stage_dir / "events.jsonl"
    journal.touch()

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for key, value in (
        ("USE_TF", "0"), ("USE_FLAX", "0"), ("TOKENIZERS_PARALLELISM", "false"),
        ("HF_HUB_DISABLE_PROGRESS_BARS", "1"), ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1"),
        ("HF_HUB_DOWNLOAD_TIMEOUT", "90"), ("HF_HUB_ETAG_TIMEOUT", "30"),
    ):
        env.setdefault(key, value)
    memory: dict[str, dict[str, int | None]] = {}
    peaks: dict[str, int] = {}
    outcome: dict[str, Any] = {}
    limited = ended = timed_out = False

    def read_events(handle: Any) -> None:
        nonlocal limited, ended
        while True:
            position = handle.tell()
            line = handle.readline()
            if not line.endswith(b"\n"):
                handle.seek(position)  # Unfinished write, or cut off by a crash.
                return
            event = json.loads(line)
            kind = event.pop("event")
            if kind == "memory":
                memory[event.pop("point")] = event
                for key, value in event.items():
                    if value is not None:
                        peaks[key] = max(peaks.get(key, 0), value)
            elif kind == "progress":
                heartbeat.emit(event["label"])
            elif kind == "limit":
                limited = True
            elif kind == "failed":
                outcome.update(code=event["code"], error_type=event["type"])
            elif kind == "end":
                ended = True
            else:
                on_event({"kind": kind, **event})

    flags = [f"-W{option}" for option in sys.warnoptions]
    process = subprocess.Popen(
        [sys.executable, *flags, "-u", str(runner), "--run-stage", str(stage_dir)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=env, encoding="ascii", errors="backslashreplace",
    )
    relay = threading.Thread(target=_relay_output, args=(process.stdout,), daemon=True)
    relay.start()
    try:
        with journal.open("rb") as handle:
            while process.poll() is None:
                read_events(handle)
                if ended:
                    # All work is recorded. Do not wait long for library teardown.
                    hard_deadline = min(hard_deadline, time.monotonic() + 15.0)
                    ended = False
                if time.monotonic() >= hard_deadline:
                    timed_out = "code" not in outcome and "after_cleanup" not in memory
                    process.kill()
                    break
                time.sleep(0.05)
            process.wait()
            read_events(handle)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        relay.join(timeout=5.0)
        if not relay.is_alive():
            process.stdout.close()

    after_exit = _wait_for_release(before)
    if timed_out:
        outcome.update(code="E_TIMEOUT")
    elif "code" not in outcome and "after_cleanup" not in memory:
        outcome.update(code="E_WORKER_CRASHED")
    status = "timeout" if timed_out else "failed" if outcome else "partial" if limited else "ok"
    cleaned = memory.get("after_cleanup", {})
    loaded = memory.get("loaded", {})
    used_peak = max(peaks.get("used", 0), heartbeat.take_peak_mb(), before or 0)
    record = {
        "stage": name,
        "status": status,
        **outcome,
        "exit_code": process.returncode,
        "duration_s": round(time.monotonic() - started, 3),
        "gpu_used_mb": {
            "before": before,
            "loaded": loaded.get("used"),
            "peak": used_peak if before is not None else None,
            "after_cleanup": cleaned.get("used"),
            "after_exit": after_exit,
        },
        "torch_mb": {
            "loaded_allocated": loaded.get("torch_allocated"),
            "peak_allocated": peaks.get("torch_peak_allocated"),
            "peak_reserved": peaks.get("torch_peak_reserved"),
            "after_cleanup_allocated": cleaned.get("torch_allocated"),
            "after_cleanup_reserved": cleaned.get("torch_reserved"),
        },
        "gpu_released": (
            None if before is None or after_exit is None
            else after_exit <= before + RELEASE_TOLERANCE_MB
        ),
    }
    with _PRINT_LOCK:
        print(json.dumps({"event": "stage_end", **record}, separators=(",", ":")), flush=True)
    return record


def write_result_zip_atomic(
    *,
    output_zip: Path,
    result_doc: dict[str, Any],
    staged_files: list[tuple[str, Path]],
    max_zip_bytes: int,
) -> None:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=output_zip.parent, prefix=".batch-", suffix=".tmp")
    os.close(fd)
    tmp_zip = Path(name)
    results = result_doc["results"]
    errors = result_doc["errors"]
    try:
        # Count the actual ZIP headers, compressed metadata and any ASR text.
        # If necessary, leave a suffix of jobs pending for the next request.
        while True:
            result_doc["telemetry"]["completed_count"] = len(results)
            result_doc["telemetry"]["failed_count"] = len(errors)
            with zipfile.ZipFile(tmp_zip, mode="w") as zf:
                zf.writestr(
                    "result.json",
                    json.dumps(result_doc, separators=(",", ":"), ensure_ascii=False),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
                for rel_path, disk_path in staged_files:
                    comp = (
                        zipfile.ZIP_STORED if rel_path.endswith(".flac") else zipfile.ZIP_DEFLATED
                    )
                    zf.write(disk_path, arcname=rel_path, compress_type=comp)
            excess = tmp_zip.stat().st_size - max_zip_bytes
            if excess <= 0:
                os.replace(tmp_zip, output_zip)
                return
            result_doc["status"] = "partial"
            if staged_files:
                while staged_files and excess > 0:
                    rel_path, _ = staged_files.pop()
                    results.pop()
                    excess -= zf.getinfo(rel_path).compress_size
            elif errors:
                del errors[len(errors) // 2:]
            else:
                raise ValueError("ZIP budget cannot hold even an empty batch summary")
    finally:
        tmp_zip.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == "--run-stage":
        return run_stage_process(Path(argv[1]))
    parser = argparse.ArgumentParser(description="Portable single-file GPU TTS batch runner")
    parser.add_argument("--output-zip", type=str, default=DEFAULT_OUTPUT_ZIP)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--dry-run-synthetic", action="store_true", default=False)
    parser.add_argument("--heartbeat-interval", type=float, default=None)
    parser.add_argument("--time-budget", type=float, default=None)
    parser.add_argument("--max-zip-bytes", type=int, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args(argv)

    started_at = time.monotonic()
    payload = load_payload()
    version = int(payload.get("version", 1))
    project = str(payload.get("project", "wowvoice"))
    request_id = str(payload.get("request_id", "unknown"))
    task = str(payload.get("task", "tts_render_batch"))
    engine_id = str(payload.get("engine_id", "synthetic"))
    inp = payload.get("input") or {}

    items: list[dict[str, Any]] = list(inp.get("items") or [])
    voice_designs: list[dict[str, Any]] = list(inp.get("voice_designs") or [])
    audio_codec = str(inp.get("audio_codec", "flac")).lower()
    max_zip_bytes = int(inp["max_zip_bytes"])
    time_budget_s = float(inp["time_budget_s"])
    if args.max_zip_bytes is not None:
        if args.max_zip_bytes < 1024:
            parser.error("--max-zip-bytes must be at least 1024")
        max_zip_bytes = min(max_zip_bytes, args.max_zip_bytes)
    if args.time_budget is not None:
        if not math.isfinite(args.time_budget) or args.time_budget <= 0:
            parser.error("--time-budget must be finite and positive")
        time_budget_s = min(time_budget_s, args.time_budget)
    if args.max_items is not None and args.max_items < 0:
        parser.error("--max-items must be non-negative")
    save_margin_s = float(inp.get("save_margin_s", 120))
    run_asr = bool(inp.get("run_asr_check", False))
    asr_model = str(inp["asr_model"])
    hb_interval = float(
        args.heartbeat_interval
        if args.heartbeat_interval is not None
        else inp.get("heartbeat_interval_s", 60)
    )

    dry_run = bool(args.dry_run_synthetic or engine_id == "synthetic")
    render = task == "tts_render_batch"
    if not dry_run and engine_id not in _ENGINES:
        raise ValueError(f"Unsupported engine_id in batch runner: {engine_id!r}")
    work_s = max(0.0, time_budget_s - save_margin_s)
    deadline = started_at + work_s
    # Leave transcription a share of the budget when synthesis runs long.
    speech_deadline = deadline - (min(90.0, 0.2 * work_s) if run_asr and render else 0.0)
    # A stage gets half of the save margin to finish its current clip.
    grace_s = max(MIN_GRACE_S, save_margin_s / 2)
    total_work = len(items) if render else len(voice_designs)

    heartbeat = HeartbeatEmitter(hb_interval, started_at, project, request_id)
    heartbeat.update(stage="bootstrap", completed=0, total=total_work)
    heartbeat.start()
    heartbeat.emit("bootstrap")

    gpu_name, vram_start, _ = query_nvidia_smi()
    device_label = "cpu-synthetic" if dry_run else ("cuda:0" if gpu_name else "cpu")
    model_revision = "synthetic-dry-run-v1" if dry_run else str(inp["model_revision"])

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    stages: list[dict[str, Any]] = []
    runtime: dict[str, Any] = {}
    references: dict[str, list[str]] = {}
    failed_voices: list[str] = []
    asr_checks: dict[str, dict[str, Any]] = {}
    asr_failure = "asr_process"

    if args.work_dir:
        Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="wvr_batch_run_", dir=args.work_dir)
    work_dir = Path(tmp_ctx.name)
    (work_dir / "audio").mkdir()
    (work_dir / "refs").mkdir()
    runner = work_dir / "stage_runner.py"
    runner.write_bytes(zlib.decompress(base64.b64decode("".join(RUNNER_ZLIB_B64.split()))))

    for voice in inp.get("voice_references") or []:
        voice_id = str(voice["voice_profile_id"])
        references[voice_id] = [
            str(unpack_reference(voice, work_dir / "refs")), str(voice["transcript"])
        ]

    def on_event(event: dict[str, Any]) -> None:
        nonlocal asr_failure
        kind = event.pop("kind")
        if kind == "clip":
            results.append(event["entry"])
            heartbeat.update(completed=len(results))
            heartbeat.emit()
        elif kind == "error":
            errors.append(event["entry"])
        elif kind == "reference":
            references[event["voice_profile_id"]] = event["clip"]
        elif kind == "voice_failed":
            failed_voices.append(event["voice_profile_id"])
        elif kind == "asr":
            asr_checks[event["job_id"]] = event["check"]
        elif kind == "asr_failed":
            asr_failure = event["stage"]
        elif kind == "runtime":
            runtime.update(event)

    def start(name: str, soft_deadline: float, **details: Any) -> dict[str, Any]:
        record = run_stage(
            {
                "stage": name,
                "engine_id": engine_id,
                "model_revision": model_revision,
                "dry_run": dry_run,
                "work_dir": str(work_dir),
                **details,
            },
            runner=runner,
            heartbeat=heartbeat,
            soft_deadline=soft_deadline,
            hard_deadline=soft_deadline + grace_s,
            on_event=on_event,
        )
        stages.append(record)
        return record

    def start_speech(name: str, *, designs: bool, hand_over: bool) -> None:
        start(
            name,
            speech_deadline,
            voice_designs=voice_designs if designs else [],
            items=[] if hand_over or not render else items,
            render=render and not hand_over,
            hand_over=hand_over,
            designed_voices=[str(voice["voice_profile_id"]) for voice in voice_designs],
            references=references,
            failed_voices=failed_voices,
            audio_codec=audio_codec,
            max_zip_bytes=max_zip_bytes,
            max_items=sys.maxsize if args.max_items is None else args.max_items,
        )

    try:
        ready = bool(total_work) and args.max_items != 0 and time.monotonic() < speech_deadline
        if ready and not dry_run:
            setup = start("setup", speech_deadline)
            if setup["status"] == "failed":
                raise RuntimeError(
                    "CUDA unavailable. Use --dry-run-synthetic for CPU verification."
                    if setup["code"] == "E_CUDA_UNAVAILABLE"
                    else f"Batch setup failed ({setup['code']}). See the output above."
                )
            ready = setup["status"] == "ok"
            device_label = "cuda:0"
        if ready:
            if not render:
                start_speech("voice_design", designs=True, hand_over=False)
            elif engine_id in ("qwen3-tts-1.7b", "synthetic") and voice_designs:
                start_speech("voice_design", designs=True, hand_over=True)
                # Without any usable voice the second model would only cost time.
                wanted = {str(voice["voice_profile_id"]) for voice in voice_designs}
                if time.monotonic() < speech_deadline and any(
                    str(item.get("voice_profile_id", "")) not in wanted - references.keys()
                    for item in items
                ):
                    start_speech("synthesis", designs=False, hand_over=False)
            else:
                start_speech("synthesis", designs=True, hand_over=False)

        vram_before_asr_mb = None
        if run_asr and results:
            asr: dict[str, Any] = {}
            if time.monotonic() < deadline:
                asr = start(
                    "asr", deadline, asr_model=asr_model,
                    clips=[{key: r[key] for key in ("job_id", "audio_rel_path")} for r in results],
                )
                vram_before_asr_mb = asr["gpu_used_mb"]["before"]
            missing = (
                {"error": "E_ASR_FAILED", "stage": asr_failure}
                if asr.get("status") == "failed" else {"skipped_budget": True}
            )
            for entry in results:
                entry["asr_check"] = asr_checks.get(entry["job_id"], dict(missing))

        heartbeat.emit("cleanup")
        vram_after_cleanup_mb = gpu_used_mb() or 0
        speech_failed = any(s["status"] == "failed" for s in stages if s["stage"] != "asr")
        if (errors or speech_failed) and not results:
            status = "error"
        elif errors or len(results) < total_work:
            status = "partial"
        else:
            status = "ok"

        duration_s = round(time.monotonic() - started_at, 3)
        peaks = [
            value for stage in stages
            for value in (stage["gpu_used_mb"]["peak"], stage["torch_mb"]["peak_allocated"])
            if value is not None
        ]
        released = [stage["gpu_released"] for stage in stages]
        telemetry = {
            "duration_s": duration_s,
            "gpu_name": gpu_name,
            "vram_at_start_mb": int(vram_start),
            "vram_before_asr_mb": vram_before_asr_mb,
            "vram_peak_mb": max([int(vram_start), *peaks]),
            "vram_after_cleanup_mb": int(vram_after_cleanup_mb),
            "completed_count": len(results),
            "failed_count": len(errors),
            "runtime": runtime,
            "stages": stages,
            "gpu_released_between_stages": (
                None if not released or None in released else all(released)
            ),
        }
        result_doc = {
            "version": version,
            "project": project,
            "request_id": request_id,
            "task": task,
            "dry_run": dry_run,
            "status": status,
            "engine_id": engine_id,
            "model_revision": model_revision,
            "device": device_label,
            "telemetry": telemetry,
            "results": results,
            "errors": errors,
        }

        heartbeat.emit("packaging")
        output_zip = Path(args.output_zip)
        write_result_zip_atomic(
            output_zip=output_zip,
            result_doc=result_doc,
            staged_files=[
                (entry["audio_rel_path"], work_dir / entry["audio_rel_path"]) for entry in results
            ],
            max_zip_bytes=max_zip_bytes,
        )
        status = result_doc["status"]
        heartbeat.stop()
        heartbeat.update(completed=len(results))
        heartbeat.emit("done")

        summary = {
            "version": version,
            "project": project,
            "request_id": request_id,
            "task": task,
            "dry_run": dry_run,
            "status": status,
            "engine_id": engine_id,
            "output_zip": str(output_zip),
            "zip_bytes": output_zip.stat().st_size,
            "completed_count": len(results),
            "failed_count": len(errors),
            "asr_failed_count": sum("error" in r.get("asr_check", {}) for r in results),
            "gpu_released_between_stages": telemetry["gpu_released_between_stages"],
            "duration_s": duration_s,
        }
        with _PRINT_LOCK:
            print(f"{RESULT_MARKER} {json.dumps(summary, separators=(',', ':'))}", flush=True)
        return 0 if status in ("ok", "partial") else 1
    finally:
        heartbeat.stop()
        tmp_ctx.cleanup()


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        sys.exit(exit_code)
'''


_NOTEBOOK_LAUNCHER = r'''#!/usr/bin/env python3
"""Run the embedded batch with a fresh module cache and relay its progress."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


if __name__ == "__main__":
    env = dict(os.environ, USE_TF="0", USE_FLAX="0", HF_HUB_DISABLE_PROGRESS_BARS="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false")
    env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
    env.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    with tempfile.TemporaryDirectory(prefix="speech-") as work:
        # A notebook can execute the submitted source without creating __file__.
        runner = Path(work) / "batch.py"
        runner.write_text(__BATCH_SOURCE__, encoding="utf-8")
        with subprocess.Popen(
            [sys.executable, "-u", str(runner), *sys.argv[1:]], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        ) as child:
            try:
                for line in child.stdout:
                    print(line, end="", flush=True)
                status = child.wait()
            finally:
                if child.poll() is None:
                    child.kill()
            if status:
                raise RuntimeError(f"Speech batch exited with code {status}")
'''


def build_single_file_batch_script(
    batch_request: BatchRequest,
    output_script_path: Path,
    *,
    max_script_bytes: int = DEFAULT_MAX_SCRIPT_BYTES,
    isolate_python: bool = False,
) -> GeneratedBatchScript:
    """Generate a self-contained runner, optionally isolated from notebook imports."""
    if max_script_bytes < 10_000:
        raise ValueError(f"max_script_bytes must be >= 10000, got {max_script_bytes}")

    payload_bytes = canonical_json(batch_request.to_payload()).encode("utf-8")
    compressed = zlib.compress(payload_bytes, level=9)
    encoded_b64 = base64.b64encode(compressed).decode("ascii")
    wrapped_b64 = "\n".join(textwrap.wrap(encoded_b64, width=88))

    script_source = _BATCH_RUNNER_TEMPLATE.replace("__SET_SEED__", inspect.getsource(set_seed))
    script_source = script_source.replace("__PCM_CONVERSION__", inspect.getsource(to_pcm16))
    script_source = script_source.replace("__MING_RUNTIME__", inspect.getsource(MingRuntime))
    script_source = script_source.replace(
        "__WHISPER_INPUT__", inspect.getsource(whisper_audio_input)
    )
    # A stage process gets its work from a file. Its copy needs no payload.
    runner_b64 = base64.b64encode(zlib.compress(script_source.encode("utf-8"), level=9))
    script_source = script_source.replace("__PAYLOAD_ZLIB_B64__", wrapped_b64)
    script_source = script_source.replace(
        "__RUNNER_ZLIB_B64__", "\n".join(textwrap.wrap(runner_b64.decode("ascii"), width=88))
    )
    try:
        ast.parse(script_source)
        if isolate_python:
            script_source = _NOTEBOOK_LAUNCHER.replace("__BATCH_SOURCE__", repr(script_source))
            ast.parse(script_source)
    except SyntaxError as exc:  # pragma: no cover - guarded by unit tests
        raise RuntimeError(f"Generated batch script has invalid Python syntax: {exc}") from exc

    script_bytes = script_source.encode("utf-8")
    if len(script_bytes) > max_script_bytes:
        raise ValueError(
            f"Generated batch script size ({len(script_bytes)} B) exceeds "
            f"max_script_bytes ({max_script_bytes} B); split batch into smaller chunks."
        )

    out_path = Path(output_script_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".tmp-{uuid.uuid4().hex}-{out_path.name}"
    try:
        tmp_path.write_bytes(script_bytes)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return GeneratedBatchScript(
        script_path=out_path,
        request_id=batch_request.request_id,
        engine_id=batch_request.engine_id,
        task=batch_request.task,
        byte_size=len(script_bytes),
        sha256=sha256_bytes(script_bytes),
        item_count=len(batch_request.items),
        voice_design_count=len(batch_request.voice_designs),
    )


def _resolve_extracted_audio_path(extract_root: Path, audio_rel_path: str) -> Path:
    if not audio_rel_path or "\x00" in audio_rel_path:
        raise BatchIntegrityError(f"Invalid audio_rel_path in result.json: {audio_rel_path!r}")
    if audio_rel_path.startswith(("/", "\\")):
        raise BatchIntegrityError(f"Absolute audio_rel_path rejected: {audio_rel_path!r}")
    parts = [p for p in re.split(r"[/\\]", audio_rel_path) if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise BatchIntegrityError(f"Unsafe audio_rel_path traversal rejected: {audio_rel_path!r}")
    candidate = extract_root.joinpath(*parts).resolve(strict=False)
    if candidate == extract_root or not candidate.is_relative_to(extract_root):
        raise BatchIntegrityError(f"audio_rel_path escapes extraction root: {audio_rel_path!r}")
    if not candidate.is_file():
        raise BatchIntegrityError(
            f"Referenced audio file missing from result.zip: {audio_rel_path!r}"
        )
    return candidate


def ingest_batch_result_zip(
    zip_path: Path,
    db: ProjectDatabase,
    artifact_store: ArtifactStore,
    *,
    project_id: str,
    expected_request_id: str | None = None,
    expected_request: BatchRequest | None = None,
    expected_project: str = DEFAULT_PROJECT_SLUG,
    ffmpeg_tools: FFmpegTools | None = None,
    max_files: int = 5000,
    max_uncompressed_bytes: int = 256 * 1024 * 1024,
) -> BatchIngestReport:
    """Safely extract, verify, decode, and ingest a remote batch `result.zip` into SQLite.

    - Uses `extract_zip_safely` (rejects path traversal, symlinks, zip bombs).
    - Validates `result.json` schema version, project slug, and optional `request_id`.
    - Verifies SHA-256 of every audio entry before mutating the database.
    - Losslessly decodes FLAC (or WAV) to PCM WAV masters via real FFmpeg `decode_to_wav`.
    - Inserts `artifact` rows with `qc_status='pending'` and `approval_status='draft'`
      (NEVER auto-approves!).
    - Updates completed `render_job` rows to `succeeded`, failed items to `failed`, and
      leaves unfinished jobs `pending` so partial batches resume cleanly via cache keys.
    """
    if db.get_project(project_id) is None:
        raise KeyError(f"Project not found: {project_id!r}")

    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise BatchIngestError(f"Batch result ZIP does not exist: {archive_path}")

    with tempfile.TemporaryDirectory(prefix="wvr_ingest_zip_") as raw_tmp:
        extract_root = Path(raw_tmp).resolve() / "archive"
        extract_zip_safely(
            archive_path,
            extract_root,
            max_files=max_files,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )

        result_json_path = extract_root / "result.json"
        if not result_json_path.is_file():
            raise BatchIngestError("result.zip is missing required root 'result.json'")

        try:
            payload = strict_json_loads(result_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError) as exc:
            raise BatchIngestError(f"Failed to parse result.json: {exc}") from exc

        if not isinstance(payload, dict):
            raise BatchIngestError("result.json must decode to a JSON object")

        version = payload.get("version")
        if type(version) is not int or version != BATCH_SCHEMA_VERSION:
            raise BatchIngestError(
                f"Unsupported result.json version {version!r}; expected {BATCH_SCHEMA_VERSION}"
            )

        project_slug = str(payload.get("project") or "")
        if project_slug != expected_project:
            raise BatchIngestError(
                f"result.json project {project_slug!r} does not match expected {expected_project!r}"
            )

        request_id = payload.get("request_id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise BatchIngestError("result.json missing non-empty 'request_id'")
        if expected_request_id is not None and request_id != expected_request_id:
            raise BatchIngestError(
                f"result.json request_id {request_id!r} does not match expected "
                f"{expected_request_id!r}"
            )

        status = str(payload.get("status") or "")
        if status not in VALID_RESULT_STATUSES:
            raise BatchIngestError(f"Invalid result.json status: {status!r}")

        raw_results = payload.get("results")
        raw_errors = payload.get("errors")
        if not isinstance(raw_results, list) or not isinstance(raw_errors, list):
            raise BatchIngestError("result.json 'results' and 'errors' must be lists")

        engine_id = payload.get("engine_id")
        if not isinstance(engine_id, str) or engine_id not in _BATCH_MODELS:
            raise BatchIntegrityError("Unknown render engine")
        if payload.get("task", "tts_render_batch") != "tts_render_batch":
            raise BatchIntegrityError("Voice auditions cannot complete render jobs")
        is_synthetic = engine_id == "synthetic"
        if (
            payload.get("model_revision") != _BATCH_MODELS[engine_id]
            or payload.get("dry_run", is_synthetic) is not is_synthetic
            or not isinstance(payload.get("device"), str)
            or not payload["device"]
            or (payload["device"] == "cpu-synthetic") != is_synthetic
        ):
            raise BatchIntegrityError("Batch model or dry-run mode does not match the engine")
        if status == "ok" and raw_errors:
            raise BatchIntegrityError("A successful batch cannot contain failed jobs")

        expected_items = {}
        if expected_request is not None:
            if (
                expected_request.request_id != request_id
                or expected_request.project != project_slug
                or expected_request.engine_id != engine_id
                or expected_request.task != "tts_render_batch"
            ):
                raise BatchIntegrityError("Batch response does not match the request")
            expected_items = {item.job_id: item for item in expected_request.items}

        # Check the entire response before writing to the store. A later invalid
        # entry must not leave the first clip in the project's masters directory.
        seen_ids: set[str] = set()
        params = _batch_job_params(project_id, engine_id)
        entries = [*raw_results, *raw_errors]
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise BatchIngestError("Every result or error entry must be an object")
            job_id = entry.get("job_id")
            if (
                not isinstance(job_id, str) or not _SAFE_ID_RE.fullmatch(job_id)
                or not portable_name(job_id) or ".." in job_id or job_id in seen_ids
            ):
                raise BatchIntegrityError("Missing, invalid or duplicate batch job ID")
            seen_ids.add(job_id)
            job = db.fetchone(
                """SELECT rj.cache_key, rj.provider_id, rj.model_revision,
                          rj.voice_profile_id, ur.utterance_id
                     FROM render_job rj
                     JOIN current_utterance_revision ur ON ur.id = rj.utterance_revision_id
                    WHERE rj.project_id = ? AND rj.id = ?""",
                (project_id, job_id),
            )
            if (
                job is None
                or job["provider_id"] not in params[1:3]
                or job["model_revision"] != params[3]
                or job["cache_key"] != entry.get("cache_key")
            ):
                raise BatchIntegrityError(f"Job or cache key mismatch for {job_id!r}")
            if expected_request is not None:
                item = expected_items.get(job_id)
                if item is None or item.cache_key != job["cache_key"]:
                    raise BatchIntegrityError("Job was not part of this request")
            if index >= len(raw_results):
                continue
            if (
                job["voice_profile_id"] != entry.get("voice_profile_id")
                or job["utterance_id"] != entry.get("utterance_id")
            ):
                raise BatchIntegrityError("Voice profile or utterance mismatch")

            codecs = (expected_request.audio_codec,) if expected_request else SUPPORTED_AUDIO_CODECS
            rel_path = entry.get("audio_rel_path")
            if rel_path not in {f"audio/{job_id}.{codec}" for codec in codecs}:
                raise BatchIntegrityError(f"Unexpected audio file for {job_id!r}")
            extracted_audio = _resolve_extracted_audio_path(extract_root, rel_path)
            expected_sha = str(entry.get("sha256", "")).lower()
            if not _SHA256_HEX_RE.fullmatch(expected_sha) or sha256_file(
                extracted_audio
            ) != expected_sha:
                raise BatchIntegrityError(f"SHA-256 mismatch for {rel_path!r}")
            with extracted_audio.open("rb") as audio_file:
                head = audio_file.read(12)
            if rel_path.endswith(".flac"):
                valid = head.startswith(b"fLaC")
            else:
                valid = head.startswith(b"RIFF") and head[8:] == b"WAVE"
            if not valid:
                raise BatchIntegrityError(f"Wrong audio container for {job_id!r}")

        if expected_request and status == "ok" and seen_ids != expected_items.keys():
            raise BatchIntegrityError("Successful batch is missing requested jobs")

        def eligible(entry: dict[str, Any]) -> bool:
            row = db.fetchone(
                _BATCH_JOB_SQL + " AND rj.id = ? AND rj.cache_key = ?",
                (*params, entry["job_id"], entry["cache_key"]),
            )
            return row is not None and voice_is_eligible(dict(row))

        staged_records = []
        skipped_count = 0
        for entry in raw_results:
            if not eligible(entry):
                skipped_count += 1
                continue
            decoded_wav = Path(raw_tmp) / f"{uuid.uuid4().hex}.wav"
            decode_to_wav(extract_root / entry["audio_rel_path"], decoded_wav, tools=ffmpeg_tools)
            probed = probe_audio(decoded_wav, tools=ffmpeg_tools)
            if (
                probed.channels != 1
                or probed.duration_ms <= 0
                or probed.sample_rate_hz != entry.get("sample_rate_hz")
                or type(entry.get("duration_ms")) is not int
                or abs(probed.duration_ms - entry["duration_ms"]) > 1
            ):
                raise BatchIntegrityError(f"Audio metadata mismatch for {entry['job_id']!r}")
            staged_records.append((entry, decoded_wav, probed))

        # BEGIN IMMEDIATE excludes another lease or review between this recheck
        # and the job transition. Already completed and cancelled jobs stay intact.
        now = utc_now_iso()
        artifact_ids: list[str] = []
        completed_job_ids: list[str] = []
        failed_job_ids: list[str] = []
        with db.transaction():
            for rec, decoded_wav, probed in staged_records:
                if not eligible(rec):
                    skipped_count += 1
                    continue
                stored = artifact_store.store_file("masters", decoded_wav, ext="wav")
                artifact_id = f"art-{uuid.uuid4().hex[:16]}"
                db.execute(
                    """
                    INSERT INTO artifact (
                        id, project_id, kind, rel_path, sha256, byte_size, format,
                        sample_rate_hz, channels, duration_ms,
                        qc_status, qc_summary_json, approval_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        artifact_id,
                        project_id,
                        "masters",
                        stored.rel_path,
                        stored.sha256,
                        stored.byte_size,
                        "wav",
                        probed.sample_rate_hz,
                        probed.channels,
                        probed.duration_ms,
                        QCStatus.PENDING.value,
                        ApprovalStatus.DRAFT.value,
                        now,
                    ),
                )
                cur = db.execute(
                    """
                    UPDATE render_job
                    SET state = ?,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        error_code = NULL,
                        error_message = NULL,
                        master_artifact_id = ?,
                        updated_at = ?
                    WHERE id = ?
                      AND project_id = ?
                      AND state = ?
                    """,
                    (
                        JobState.SUCCEEDED.value,
                        artifact_id,
                        now,
                        rec["job_id"],
                        project_id,
                        JobState.PENDING.value,
                    ),
                )
                if cur.rowcount != 1:
                    raise BatchIngestError("Render job changed while committing the batch")
                artifact_ids.append(artifact_id)
                completed_job_ids.append(rec["job_id"])

            for err_entry in raw_errors:
                if not eligible(err_entry):
                    skipped_count += 1
                    continue
                err_job_id = err_entry["job_id"]
                err_code = str(err_entry.get("code") or "E_SYNTHESIS_FAILED")
                err_msg = str(err_entry.get("message") or "Remote batch item failed")
                cur = db.execute(
                    """
                    UPDATE render_job
                    SET state = ?,
                        attempt_count = attempt_count + 1,
                        lease_owner = NULL,
                        lease_expires_at = NULL,
                        error_code = ?,
                        error_message = ?,
                        updated_at = ?
                    WHERE id = ?
                      AND project_id = ?
                      AND state = ?
                    """,
                    (
                        JobState.FAILED.value,
                        err_code,
                        err_msg,
                        now,
                        err_job_id,
                        project_id,
                        JobState.PENDING.value,
                    ),
                )
                if cur.rowcount == 1:
                    failed_job_ids.append(err_job_id)

        rem_row = db.fetchone(
            "SELECT COUNT(*) AS cnt FROM render_job WHERE project_id = ? AND state = ?",
            (project_id, JobState.PENDING.value),
        )
        pending_remaining = int(rem_row["cnt"]) if rem_row is not None else 0

        raw_telemetry = payload.get("telemetry")
        telemetry = dict(raw_telemetry) if isinstance(raw_telemetry, dict) else {}

        return BatchIngestReport(
            request_id=request_id,
            project=project_slug,
            status=status,
            engine_id=str(payload.get("engine_id") or ""),
            model_revision=str(payload.get("model_revision") or ""),
            device=str(payload.get("device") or ""),
            ingested_count=len(completed_job_ids),
            failed_count=len(failed_job_ids),
            skipped_count=skipped_count,
            pending_remaining_count=pending_remaining,
            artifact_ids=tuple(artifact_ids),
            completed_job_ids=tuple(completed_job_ids),
            failed_job_ids=tuple(failed_job_ids),
            telemetry=telemetry,
        )


__all__ = [
    "BATCH_SCHEMA_VERSION",
    "BatchIngestError",
    "BatchIngestReport",
    "BatchIntegrityError",
    "BatchRenderItem",
    "BatchRequest",
    "BatchVoiceDesignItem",
    "BatchVoiceReference",
    "DEFAULT_ASR_MODEL",
    "DEFAULT_HEARTBEAT_INTERVAL_S",
    "DEFAULT_MAX_SCRIPT_BYTES",
    "DEFAULT_MAX_ZIP_BYTES",
    "DEFAULT_PROJECT_SLUG",
    "DEFAULT_SAVE_MARGIN_S",
    "DEFAULT_TIME_BUDGET_S",
    "GeneratedBatchScript",
    "RESULT_JSON_MARKER",
    "SUPPORTED_AUDIO_CODECS",
    "SUPPORTED_BATCH_ENGINES",
    "SUPPORTED_BATCH_TASKS",
    "build_batch_request_from_queue",
    "build_single_file_batch_script",
    "ingest_batch_result_zip",
    "parse_result_json_marker",
]
