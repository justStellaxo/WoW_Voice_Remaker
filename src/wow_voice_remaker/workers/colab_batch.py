"""Opt-in single-file remote GPU batch runner generator and lossless result.zip ingester.

Generates one self-contained, portable UTF-8 Python runner script (<= 950 KB) with a
zlib+base64 compressed versioned JSON payload, periodic JSONL heartbeats, GPU VRAM
telemetry and cleanup, lossless FLAC packaging, and atomic `result.zip` output.
Ingests verified `result.zip` archives safely back into SQLite and `ArtifactStore` with
partial-resume cache deduplication.
"""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import tempfile
import textwrap
import uuid
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.mastering import FFmpegTools, decode_to_wav, probe_audio
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    JobState,
    QCStatus,
    RemakerError,
    SecurityError,
    canonical_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from wow_voice_remaker.security.archives import extract_zip_safely
from wow_voice_remaker.storage.artifact_store import ArtifactStore

BATCH_SCHEMA_VERSION: int = 1
DEFAULT_PROJECT_SLUG: str = "wowvoice"
DEFAULT_MAX_SCRIPT_BYTES: int = 950_000
DEFAULT_MAX_ZIP_BYTES: int = 62_914_560  # 60 MiB
DEFAULT_TIME_BUDGET_S: int = 900
DEFAULT_SAVE_MARGIN_S: int = 120
DEFAULT_HEARTBEAT_INTERVAL_S: int = 60
DEFAULT_ASR_MODEL: str = "Systran/faster-whisper-large-v3-turbo"
RESULT_JSON_MARKER: str = "RESULT_JSON"

SUPPORTED_BATCH_TASKS: tuple[str, ...] = (
    "tts_render_batch",
    "voice_design_batch",
)
SUPPORTED_BATCH_ENGINES: tuple[str, ...] = (
    "qwen3-tts-1.7b",
    "voxcpm2",
    "ming-3.0-tts-0.5b",
    "ming-3.0-tts-tiny",
    "synthetic",
)
SUPPORTED_AUDIO_CODECS: tuple[str, ...] = ("flac", "wav")
VALID_RESULT_STATUSES: frozenset[str] = frozenset({"ok", "partial", "error", "cancelled"})

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class BatchIngestError(RemakerError):
    """Invalid, incomplete, or mismatched remote batch result archive."""


class BatchIntegrityError(BatchIngestError, SecurityError):
    """SHA-256 checksum, path, or cache-key integrity failure while ingesting result.zip."""


def _validate_safe_id(value: str, field_name: str) -> str:
    cleaned = str(value).strip()
    if not cleaned or not _SAFE_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Unsafe or empty {field_name}: {value!r}")
    return cleaned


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
        if not self.description.strip():
            raise ValueError("BatchVoiceDesignItem.description must be non-empty")
        if not self.audition_text.strip():
            raise ValueError("BatchVoiceDesignItem.audition_text must be non-empty")
        if not self.locale.strip():
            raise ValueError("BatchVoiceDesignItem.locale must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "voice_profile_id": self.voice_profile_id,
            "description": self.description,
            "audition_text": self.audition_text,
            "locale": self.locale,
            "seed": int(self.seed),
            "archetype_hints": dict(self.archetype_hints),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchVoiceDesignItem:
        raw_hints = data.get("archetype_hints")
        hints = (
            {str(k): str(v) for k, v in raw_hints.items()} if isinstance(raw_hints, Mapping) else {}
        )
        return cls(
            voice_profile_id=str(data["voice_profile_id"]),
            description=str(data["description"]),
            audition_text=str(data["audition_text"]),
            locale=str(data.get("locale", "enUS")),
            seed=int(data.get("seed", 0)),
            archetype_hints=hints,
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
    reference_transcript: str | None = None
    reference_audio_b64: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "job_id", _validate_safe_id(self.job_id, "job_id"))
        if not str(self.utterance_id).strip():
            raise ValueError("BatchRenderItem.utterance_id must be non-empty")
        if not str(self.cache_key).strip():
            raise ValueError("BatchRenderItem.cache_key must be non-empty")
        if not str(self.text).strip():
            raise ValueError("BatchRenderItem.text must be non-empty")
        if not str(self.locale).strip():
            raise ValueError("BatchRenderItem.locale must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "utterance_id": self.utterance_id,
            "cache_key": self.cache_key,
            "text": self.text,
            "locale": self.locale,
            "voice_profile_id": self.voice_profile_id,
            "delivery": dict(self.delivery),
            "seed": int(self.seed),
            "archetype_hints": dict(self.archetype_hints),
        }
        if self.reference_transcript is not None:
            payload["reference_transcript"] = self.reference_transcript
        if self.reference_audio_b64 is not None:
            payload["reference_audio_b64"] = self.reference_audio_b64
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchRenderItem:
        raw_delivery = data.get("delivery")
        delivery = dict(raw_delivery) if isinstance(raw_delivery, Mapping) else {}
        raw_hints = data.get("archetype_hints")
        hints = (
            {str(k): str(v) for k, v in raw_hints.items()} if isinstance(raw_hints, Mapping) else {}
        )
        ref_txt = data.get("reference_transcript")
        ref_b64 = data.get("reference_audio_b64")
        return cls(
            job_id=str(data["job_id"]),
            utterance_id=str(data["utterance_id"]),
            cache_key=str(data["cache_key"]),
            text=str(data["text"]),
            locale=str(data.get("locale", "enUS")),
            voice_profile_id=str(data.get("voice_profile_id", "")),
            delivery=delivery,
            seed=int(data.get("seed", 0)),
            archetype_hints=hints,
            reference_transcript=str(ref_txt) if ref_txt is not None else None,
            reference_audio_b64=str(ref_b64) if ref_b64 is not None else None,
        )


@dataclass(frozen=True, slots=True)
class BatchRequest:
    """Versioned v1 remote GPU batch request contract."""

    request_id: str
    task: str = "tts_render_batch"
    engine_id: str = "qwen3-tts-1.7b"
    items: tuple[BatchRenderItem, ...] = ()
    voice_designs: tuple[BatchVoiceDesignItem, ...] = ()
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
        if self.version != BATCH_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported batch schema version {self.version}; expected {BATCH_SCHEMA_VERSION}"
            )
        object.__setattr__(self, "request_id", _validate_safe_id(self.request_id, "request_id"))
        if not self.project.strip():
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

    def to_payload(self) -> dict[str, Any]:
        """Serialize to the canonical versioned JSON request payload."""
        input_obj: dict[str, Any] = {
            "items": [item.to_dict() for item in self.items],
            "voice_designs": [vd.to_dict() for vd in self.voice_designs],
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
        return cls(
            version=int(data.get("version", BATCH_SCHEMA_VERSION)),
            project=str(data.get("project", DEFAULT_PROJECT_SLUG)),
            request_id=str(data["request_id"]),
            task=str(data["task"]),
            engine_id=str(data["engine_id"]),
            items=items,
            voice_designs=designs,
            audio_codec=str(inp.get("audio_codec", "flac")),
            max_zip_bytes=int(inp.get("max_zip_bytes", DEFAULT_MAX_ZIP_BYTES)),
            time_budget_s=int(inp.get("time_budget_s", DEFAULT_TIME_BUDGET_S)),
            save_margin_s=int(inp.get("save_margin_s", DEFAULT_SAVE_MARGIN_S)),
            run_asr_check=bool(inp.get("run_asr_check", False)),
            asr_model=str(inp.get("asr_model", DEFAULT_ASR_MODEL)),
            heartbeat_interval_s=int(
                inp.get("heartbeat_interval_s", DEFAULT_HEARTBEAT_INTERVAL_S)
            ),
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
) -> BatchRequest:
    """Export pending SQLite `render_job` rows into a portable `BatchRequest`."""
    sql = """
        SELECT
            rj.id AS job_id,
            rj.cache_key AS cache_key,
            rj.voice_profile_id AS voice_profile_id,
            rj.generation_params_json AS generation_params_json,
            ur.utterance_id AS utterance_id,
            ur.spoken_text AS spoken_text,
            ur.delivery_plan_json AS delivery_plan_json,
            u.locale AS locale,
            vp.design_instruction AS design_instruction,
            vp.reference_transcript AS reference_transcript,
            vp.archetype_id AS archetype_id
        FROM render_job rj
        JOIN utterance_revision ur ON ur.id = rj.utterance_revision_id
        JOIN utterance u ON u.id = ur.utterance_id
        JOIN voice_profile vp ON vp.id = rj.voice_profile_id
        WHERE rj.project_id = ? AND rj.state = ?
        ORDER BY rj.created_at ASC, rj.id ASC
    """
    params: list[Any] = [project_id, JobState.PENDING.value]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(max(1, int(limit)))

    rows = db.fetchall(sql, params)
    items: list[BatchRenderItem] = []
    designs_by_profile: dict[str, BatchVoiceDesignItem] = {}

    for row in rows:
        try:
            gen_params = json.loads(str(row["generation_params_json"] or "{}"))
        except json.JSONDecodeError:
            gen_params = {}
        try:
            delivery = json.loads(str(row["delivery_plan_json"] or "{}"))
        except json.JSONDecodeError:
            delivery = {}

        vp_id = str(row["voice_profile_id"])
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
                delivery=delivery if isinstance(delivery, dict) else {},
                seed=int(gen_params.get("seed", 0)) if isinstance(gen_params, dict) else 0,
                archetype_hints=hints,
                reference_transcript=(
                    str(row["reference_transcript"])
                    if row["reference_transcript"] is not None
                    else None
                ),
            )
        )

        design_inst = str(row["design_instruction"] or "").strip()
        if design_inst and vp_id not in designs_by_profile:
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
        items=tuple(items),
        voice_designs=tuple(designs_by_profile.values()),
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
        parsed = json.loads(found)
    except json.JSONDecodeError as exc:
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
"""

from __future__ import annotations

import argparse
import array
import base64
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
import wave
import zipfile
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PAYLOAD_ZLIB_B64 = """
__PAYLOAD_ZLIB_B64__
"""

RESULT_MARKER = "RESULT_JSON"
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


def query_torch_peak_vram_mb() -> int:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return 0
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return 0
    try:
        if cuda_mod.is_available():
            return int(cuda_mod.max_memory_allocated() // (1024 * 1024))
    except Exception:
        return 0
    return 0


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        try:
            np_mod.random.seed(seed % (2**32))
        except Exception:
            pass
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            torch_mod.manual_seed(seed)
            if torch_mod.cuda.is_available():
                torch_mod.cuda.manual_seed_all(seed)
        except Exception:
            pass


def map_qwen_lang(locale: str) -> str:
    cleaned = locale.strip().replace("-", "").replace("_", "").lower()
    return _LOCALE_TO_QWEN.get(cleaned) or _LOCALE_TO_QWEN.get(cleaned[:2], "Auto")


def map_iso_lang(locale: str) -> str:
    cleaned = locale.strip().replace("-", "").replace("_", "").lower()
    return cleaned[:2] if len(cleaned) >= 2 else "en"


def ensure_packages(specs: list[tuple[str, str]]) -> None:
    missing: list[str] = []
    for mod_name, pip_pkg in specs:
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pip_pkg)
    if missing:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            check=True,
        )


def to_pcm16(raw_samples: Any) -> array.array:
    obj = raw_samples
    if hasattr(obj, "detach") and callable(obj.detach):
        obj = obj.detach()
    if hasattr(obj, "cpu") and callable(obj.cpu):
        obj = obj.cpu()
    if hasattr(obj, "float") and callable(obj.float) and not isinstance(obj, float):
        obj = obj.float()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        obj = obj.tolist()
    while isinstance(obj, list) and obj and isinstance(obj[0], list):
        obj = obj[0]
    if isinstance(obj, array.array) and obj.typecode == "h":
        return obj
    pcm = array.array("h")
    for val in obj:
        fv = float(val)
        if not math.isfinite(fv):
            fv = 0.0
        scaled = int(round(fv * 32767.0)) if -1.0 <= fv <= 1.0 else int(round(fv))
        pcm.append(max(-32768, min(32767, scaled)))
    return pcm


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
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(f"FFmpeg FLAC encode failed: {proc.stderr.strip()}")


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

    def __init__(self, interval_s: float, started_at: float) -> None:
        self.interval_s = max(0.1, min(60.0, float(interval_s)))
        self.started_at = started_at
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "init"
        self._completed = 0
        self._total = 0
        self._thread = threading.Thread(
            target=self._loop, name="batch-heartbeat", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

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
        _gpu, vram_used, _free = query_nvidia_smi()
        line = json.dumps(
            {
                "event": "heartbeat",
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

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.emit()


def run_optional_asr_check(
    *,
    results: list[dict[str, Any]],
    audio_dir: Path,
    asr_model_id: str,
    dry_run: bool,
    heartbeat: HeartbeatEmitter,
) -> None:
    heartbeat.emit("asr_check")
    if dry_run:
        for entry in results:
            entry["asr_check"] = {"skipped_dry_run": True}
        return

    ensure_packages([("faster_whisper", "faster-whisper")])
    import torch  # type: ignore[import-not-found]
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(asr_model_id, device=device, compute_type=compute_type)
    try:
        for entry in results:
            clip_path = audio_dir.parent / entry["audio_rel_path"]
            segs, _info = model.transcribe(str(clip_path), vad_filter=True)
            seg_list = list(segs)
            text = " ".join(str(s.text).strip() for s in seg_list if str(s.text).strip())
            confs = [
                max(0.0, min(1.0, math.exp(max(-10.0, min(0.0, float(s.avg_logprob))))))
                for s in seg_list
            ]
            avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
            entry["asr_check"] = {"text": text, "confidence": avg_conf, "model": asr_model_id}
    finally:
        del model
        cleanup_gpu_memory()


def write_result_zip_atomic(
    *,
    output_zip: Path,
    result_doc: dict[str, Any],
    staged_files: list[tuple[str, Path]],
) -> None:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.parent / f"{output_zip.name}.tmp"
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "result.json",
                json.dumps(result_doc, indent=2, ensure_ascii=False).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            for rel_path, disk_path in staged_files:
                comp = (
                    zipfile.ZIP_STORED
                    if rel_path.lower().endswith(".flac")
                    else zipfile.ZIP_DEFLATED
                )
                zf.write(disk_path, arcname=rel_path, compress_type=comp)
        os.replace(tmp_zip, output_zip)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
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
    max_zip_bytes = int(
        args.max_zip_bytes
        if args.max_zip_bytes is not None
        else inp.get("max_zip_bytes", 62_914_560)
    )
    time_budget_s = float(
        args.time_budget if args.time_budget is not None else inp.get("time_budget_s", 900)
    )
    save_margin_s = float(inp.get("save_margin_s", 120))
    run_asr = bool(inp.get("run_asr_check", False))
    asr_model = str(inp.get("asr_model", "Systran/faster-whisper-large-v3-turbo"))
    hb_interval = float(
        args.heartbeat_interval
        if args.heartbeat_interval is not None
        else inp.get("heartbeat_interval_s", 60)
    )

    dry_run = bool(args.dry_run_synthetic or engine_id == "synthetic")
    deadline = started_at + max(1.0, time_budget_s - save_margin_s)
    total_work = len(voice_designs) if task == "voice_design_batch" else len(items)

    heartbeat = HeartbeatEmitter(hb_interval, started_at)
    heartbeat.update(stage="bootstrap", completed=0, total=total_work)
    heartbeat.start()
    heartbeat.emit("bootstrap")

    gpu_name, vram_start, _ = query_nvidia_smi()
    vram_peak_mb = vram_start
    device_label = "cpu-synthetic" if dry_run else ("cuda:0" if gpu_name else "cpu")
    model_revision = str(inp.get("model_revision") or engine_id)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    staged_files: list[tuple[str, Path]] = []
    cumulative_zip_bytes = 32_768  # Reserve headroom for result.json and ZIP directory
    partial_triggered = False

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir:
        work_dir = Path(args.work_dir)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="wvr_batch_run_")
        work_dir = Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = work_dir / "audio"
    refs_dir = work_dir / "refs"
    audio_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    def _record_vram() -> None:
        nonlocal vram_peak_mb
        _g, used, _f = query_nvidia_smi()
        vram_peak_mb = max(vram_peak_mb, used, query_torch_peak_vram_mb())

    def _can_continue(processed_now: int) -> bool:
        nonlocal partial_triggered
        if args.max_items is not None and processed_now >= args.max_items:
            partial_triggered = True
            return False
        if time.monotonic() >= deadline:
            partial_triggered = True
            return False
        return True

    def _stage_output(
        *,
        job_id: str,
        utterance_id: str,
        cache_key: str,
        voice_profile_id: str,
        raw_wav: Path,
        sample_rate_hz: int,
        duration_ms: int,
        elapsed_item_s: float,
    ) -> bool:
        nonlocal cumulative_zip_bytes, partial_triggered
        ext = "flac" if audio_codec == "flac" else "wav"
        rel_path = f"audio/{job_id}.{ext}"
        final_audio = audio_dir / f"{job_id}.{ext}"
        encode_audio_from_wav(raw_wav, final_audio, audio_codec)
        file_bytes = final_audio.stat().st_size
        if cumulative_zip_bytes + file_bytes > max_zip_bytes:
            final_audio.unlink(missing_ok=True)
            partial_triggered = True
            return False
        cumulative_zip_bytes += file_bytes + 256
        staged_files.append((rel_path, final_audio))
        rtf = round(elapsed_item_s / max(duration_ms / 1000.0, 0.001), 4)
        results.append(
            {
                "job_id": job_id,
                "utterance_id": utterance_id,
                "cache_key": cache_key,
                "audio_rel_path": rel_path,
                "sha256": sha256_file(final_audio),
                "sample_rate_hz": int(sample_rate_hz),
                "duration_ms": int(duration_ms),
                "rtf": rtf,
                "voice_profile_id": voice_profile_id,
            }
        )
        return True

    try:
        ref_clips: dict[str, tuple[Path, str]] = {}

        if dry_run:
            model_revision = "synthetic-dry-run-v1"
            sr_hz = 24000
            if task == "voice_design_batch":
                heartbeat.emit("voice_design")
                for idx, vd in enumerate(voice_designs):
                    if not _can_continue(idx):
                        break
                    t0 = time.monotonic()
                    vp_id = str(vd["voice_profile_id"])
                    pcm = synthesize_synthetic_pcm(
                        str(vd["audition_text"]), vp_id, int(vd.get("seed", 0)), sr_hz
                    )
                    raw_wav = work_dir / f"raw_{vp_id}.wav"
                    dur_ms = write_wav_pcm16(raw_wav, pcm, sr_hz)
                    ok = _stage_output(
                        job_id=vp_id,
                        utterance_id=vp_id,
                        cache_key=sha256_file(raw_wav),
                        voice_profile_id=vp_id,
                        raw_wav=raw_wav,
                        sample_rate_hz=sr_hz,
                        duration_ms=dur_ms,
                        elapsed_item_s=time.monotonic() - t0,
                    )
                    if not ok:
                        break
                    heartbeat.update(completed=len(results))
            else:
                for vd in voice_designs:
                    vp_id = str(vd["voice_profile_id"])
                    ref_wav = refs_dir / f"{vp_id}.wav"
                    pcm = synthesize_synthetic_pcm(
                        str(vd["audition_text"]), vp_id, int(vd.get("seed", 0)), sr_hz
                    )
                    write_wav_pcm16(ref_wav, pcm, sr_hz)
                    ref_clips[vp_id] = (ref_wav, str(vd["audition_text"]))

                heartbeat.emit("synthesis")
                for idx, item in enumerate(items):
                    if not _can_continue(idx):
                        break
                    t0 = time.monotonic()
                    job_id = str(item["job_id"])
                    vp_id = str(item.get("voice_profile_id", ""))
                    pcm = synthesize_synthetic_pcm(
                        str(item["text"]), vp_id or job_id, int(item.get("seed", 0)), sr_hz
                    )
                    raw_wav = work_dir / f"raw_{job_id}.wav"
                    dur_ms = write_wav_pcm16(raw_wav, pcm, sr_hz)
                    ok = _stage_output(
                        job_id=job_id,
                        utterance_id=str(item["utterance_id"]),
                        cache_key=str(item["cache_key"]),
                        voice_profile_id=vp_id,
                        raw_wav=raw_wav,
                        sample_rate_hz=sr_hz,
                        duration_ms=dur_ms,
                        elapsed_item_s=time.monotonic() - t0,
                    )
                    if not ok:
                        break
                    heartbeat.update(completed=len(results))
                    heartbeat.emit("synthesis_progress")

        elif engine_id == "qwen3-tts-1.7b":
            ensure_packages([("torch", "torch"), ("soundfile", "soundfile"),
                             ("qwen_tts", "qwen-tts")])
            import torch  # type: ignore[import-not-found]
            from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

            device_label = "cuda:0" if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.bfloat16 if device_label.startswith("cuda") else torch.float32
            model_revision = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

            if voice_designs:
                heartbeat.emit("model_load:qwen3-voicedesign")
                design_model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                    device_map=device_label,
                    dtype=torch_dtype,
                )
                try:
                    _record_vram()
                    for idx, vd in enumerate(voice_designs):
                        if task == "voice_design_batch" and not _can_continue(idx):
                            break
                        vp_id = str(vd["voice_profile_id"])
                        t0 = time.monotonic()
                        set_seed(int(vd.get("seed", 0)))
                        wavs, sr = design_model.generate_voice_design(
                            text=str(vd["audition_text"]),
                            language=map_qwen_lang(str(vd.get("locale", "enUS"))),
                            instruct=str(vd["description"]),
                        )
                        ref_wav = refs_dir / f"{vp_id}.wav"
                        dur_ms = write_wav_pcm16(ref_wav, wavs[0], int(sr or 24000))
                        ref_clips[vp_id] = (ref_wav, str(vd["audition_text"]))
                        _record_vram()
                        if task == "voice_design_batch":
                            ok = _stage_output(
                                job_id=vp_id,
                                utterance_id=vp_id,
                                cache_key=sha256_file(ref_wav),
                                voice_profile_id=vp_id,
                                raw_wav=ref_wav,
                                sample_rate_hz=int(sr or 24000),
                                duration_ms=dur_ms,
                                elapsed_item_s=time.monotonic() - t0,
                            )
                            if not ok:
                                break
                            heartbeat.update(completed=len(results))
                finally:
                    del design_model
                    cleanup_gpu_memory()

            if task == "tts_render_batch" and items:
                heartbeat.emit("model_load:qwen3-base")
                base_model = Qwen3TTSModel.from_pretrained(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                    device_map=device_label,
                    dtype=torch_dtype,
                )
                clone_prompts: dict[str, Any] = {}
                try:
                    _record_vram()
                    for vp_id, (ref_wav, ref_txt) in ref_clips.items():
                        clone_prompts[vp_id] = base_model.create_voice_clone_prompt(
                            ref_audio=str(ref_wav),
                            ref_text=ref_txt,
                            x_vector_only_mode=not bool(ref_txt.strip()),
                        )

                    heartbeat.emit("synthesis")
                    for idx, item in enumerate(items):
                        if not _can_continue(idx):
                            break
                        job_id = str(item["job_id"])
                        vp_id = str(item.get("voice_profile_id", ""))
                        t0 = time.monotonic()
                        try:
                            set_seed(int(item.get("seed", 0)))
                            lang = map_qwen_lang(str(item.get("locale", "enUS")))
                            if vp_id in clone_prompts:
                                wavs, sr = base_model.generate_voice_clone(
                                    text=str(item["text"]),
                                    language=lang,
                                    voice_clone_prompt=clone_prompts[vp_id],
                                )
                            elif item.get("reference_audio_b64"):
                                emb_wav = refs_dir / f"item_{job_id}.wav"
                                emb_wav.write_bytes(base64.b64decode(item["reference_audio_b64"]))
                                rtxt = str(item.get("reference_transcript") or "").strip()
                                wavs, sr = base_model.generate_voice_clone(
                                    text=str(item["text"]),
                                    language=lang,
                                    ref_audio=str(emb_wav),
                                    ref_text=rtxt or None,
                                    x_vector_only_mode=not bool(rtxt),
                                )
                            else:
                                raise RuntimeError(
                                    f"No clone prompt or reference audio for profile {vp_id!r}"
                                )
                            raw_wav = work_dir / f"raw_{job_id}.wav"
                            dur_ms = write_wav_pcm16(raw_wav, wavs[0], int(sr or 24000))
                            _record_vram()
                            ok = _stage_output(
                                job_id=job_id,
                                utterance_id=str(item["utterance_id"]),
                                cache_key=str(item["cache_key"]),
                                voice_profile_id=vp_id,
                                raw_wav=raw_wav,
                                sample_rate_hz=int(sr or 24000),
                                duration_ms=dur_ms,
                                elapsed_item_s=time.monotonic() - t0,
                            )
                            if not ok:
                                break
                            heartbeat.update(completed=len(results))
                        except Exception as exc:
                            code = "E_CUDA_OOM" if is_cuda_oom(exc) else "E_SYNTHESIS_FAILED"
                            if code == "E_CUDA_OOM":
                                cleanup_gpu_memory()
                            errors.append(
                                {
                                    "job_id": job_id,
                                    "code": code,
                                    "message": str(exc),
                                    "retryable": code == "E_CUDA_OOM",
                                }
                            )
                finally:
                    clone_prompts.clear()
                    del base_model
                    cleanup_gpu_memory()

        elif engine_id == "voxcpm2":
            ensure_packages([("torch", "torch"), ("soundfile", "soundfile"),
                             ("voxcpm", "voxcpm")])
            import torch  # type: ignore[import-not-found]
            from voxcpm import VoxCPM  # type: ignore[import-not-found]

            device_label = "cuda:0" if torch.cuda.is_available() else "cpu"
            model_revision = "openbmb/VoxCPM2"
            heartbeat.emit("model_load:voxcpm2")
            model = VoxCPM.from_pretrained("openbmb/VoxCPM2")
            sr_hz = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
            try:
                _record_vram()
                for idx, vd in enumerate(voice_designs):
                    if task == "voice_design_batch" and not _can_continue(idx):
                        break
                    vp_id = str(vd["voice_profile_id"])
                    t0 = time.monotonic()
                    set_seed(int(vd.get("seed", 0)))
                    wav = model.generate(text=f"({vd['description']}){vd['audition_text']}")
                    ref_wav = refs_dir / f"{vp_id}.wav"
                    dur_ms = write_wav_pcm16(ref_wav, wav, sr_hz)
                    ref_clips[vp_id] = (ref_wav, str(vd["audition_text"]))
                    _record_vram()
                    if task == "voice_design_batch":
                        ok = _stage_output(
                            job_id=vp_id,
                            utterance_id=vp_id,
                            cache_key=sha256_file(ref_wav),
                            voice_profile_id=vp_id,
                            raw_wav=ref_wav,
                            sample_rate_hz=sr_hz,
                            duration_ms=dur_ms,
                            elapsed_item_s=time.monotonic() - t0,
                        )
                        if not ok:
                            break
                        heartbeat.update(completed=len(results))

                if task == "tts_render_batch":
                    heartbeat.emit("synthesis")
                    for idx, item in enumerate(items):
                        if not _can_continue(idx):
                            break
                        job_id = str(item["job_id"])
                        vp_id = str(item.get("voice_profile_id", ""))
                        t0 = time.monotonic()
                        try:
                            set_seed(int(item.get("seed", 0)))
                            kwargs: dict[str, Any] = {"text": str(item["text"])}
                            if vp_id in ref_clips:
                                rw, rt = ref_clips[vp_id]
                                kwargs["prompt_wav_path"] = str(rw)
                                kwargs["prompt_text"] = rt
                                kwargs["reference_wav_path"] = str(rw)
                            wav = model.generate(**kwargs)
                            raw_wav = work_dir / f"raw_{job_id}.wav"
                            dur_ms = write_wav_pcm16(raw_wav, wav, sr_hz)
                            _record_vram()
                            ok = _stage_output(
                                job_id=job_id,
                                utterance_id=str(item["utterance_id"]),
                                cache_key=str(item["cache_key"]),
                                voice_profile_id=vp_id,
                                raw_wav=raw_wav,
                                sample_rate_hz=sr_hz,
                                duration_ms=dur_ms,
                                elapsed_item_s=time.monotonic() - t0,
                            )
                            if not ok:
                                break
                            heartbeat.update(completed=len(results))
                        except Exception as exc:
                            code = "E_CUDA_OOM" if is_cuda_oom(exc) else "E_SYNTHESIS_FAILED"
                            if code == "E_CUDA_OOM":
                                cleanup_gpu_memory()
                            errors.append(
                                {
                                    "job_id": job_id,
                                    "code": code,
                                    "message": str(exc),
                                    "retryable": code == "E_CUDA_OOM",
                                }
                            )
            finally:
                del model
                cleanup_gpu_memory()

        elif engine_id in ("ming-3.0-tts-0.5b", "ming-3.0-tts-tiny"):
            ensure_packages([("torch", "torch"), ("soundfile", "soundfile"),
                             ("transformers", "transformers")])
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

            ckpt = (
                "inclusionAI/Ming-3.0-tts-tiny"
                if engine_id == "ming-3.0-tts-tiny"
                else "inclusionAI/Ming-3.0-tts-0.5B"
            )
            device_label = "cuda:0" if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.bfloat16 if "tiny" in ckpt else torch.float16
            if device_label == "cpu":
                torch_dtype = torch.float32
            model_revision = ckpt
            heartbeat.emit(f"model_load:{engine_id}")
            processor = AutoProcessor.from_pretrained(ckpt)
            model = AutoModel.from_pretrained(ckpt, torch_dtype=torch_dtype).to(device_label)
            try:
                _record_vram()
                for idx, vd in enumerate(voice_designs):
                    if task == "voice_design_batch" and not _can_continue(idx):
                        break
                    vp_id = str(vd["voice_profile_id"])
                    t0 = time.monotonic()
                    set_seed(int(vd.get("seed", 0)))
                    vd_kwargs = {
                        "text": str(vd["audition_text"]),
                        "language": map_iso_lang(str(vd.get("locale", "enUS"))),
                        "voice_description": str(vd["description"]),
                    }
                    if hasattr(model, "generate_speech"):
                        out = model.generate_speech(**vd_kwargs)
                    else:
                        inputs = processor(**vd_kwargs)
                        out = model.generate(**inputs)
                    wav, sr_val = out if isinstance(out, tuple) else (out, 44100)
                    ref_wav = refs_dir / f"{vp_id}.wav"
                    dur_ms = write_wav_pcm16(ref_wav, wav, int(sr_val or 44100))
                    ref_clips[vp_id] = (ref_wav, str(vd["audition_text"]))
                    _record_vram()
                    if task == "voice_design_batch":
                        ok = _stage_output(
                            job_id=vp_id,
                            utterance_id=vp_id,
                            cache_key=sha256_file(ref_wav),
                            voice_profile_id=vp_id,
                            raw_wav=ref_wav,
                            sample_rate_hz=int(sr_val or 44100),
                            duration_ms=dur_ms,
                            elapsed_item_s=time.monotonic() - t0,
                        )
                        if not ok:
                            break
                        heartbeat.update(completed=len(results))

                if task == "tts_render_batch":
                    heartbeat.emit("synthesis")
                    for idx, item in enumerate(items):
                        if not _can_continue(idx):
                            break
                        job_id = str(item["job_id"])
                        vp_id = str(item.get("voice_profile_id", ""))
                        delivery = item.get("delivery") or {}
                        t0 = time.monotonic()
                        try:
                            set_seed(int(item.get("seed", 0)))
                            kwargs: dict[str, Any] = {
                                "text": str(item["text"]),
                                "language": map_iso_lang(str(item.get("locale", "enUS"))),
                                "emotion": str(delivery.get("style", "neutral")),
                                "speed": float(delivery.get("pace", 1.0)),
                                "energy": float(delivery.get("energy", 0.5)),
                            }
                            if vp_id in ref_clips:
                                rw, rt = ref_clips[vp_id]
                                kwargs["reference_audio"] = str(rw)
                                kwargs["reference_text"] = rt
                            if hasattr(model, "generate_speech"):
                                out = model.generate_speech(**kwargs)
                            else:
                                inputs = processor(**kwargs)
                                out = model.generate(**inputs)
                            wav, sr_val = out if isinstance(out, tuple) else (out, 44100)
                            raw_wav = work_dir / f"raw_{job_id}.wav"
                            dur_ms = write_wav_pcm16(raw_wav, wav, int(sr_val or 44100))
                            _record_vram()
                            ok = _stage_output(
                                job_id=job_id,
                                utterance_id=str(item["utterance_id"]),
                                cache_key=str(item["cache_key"]),
                                voice_profile_id=vp_id,
                                raw_wav=raw_wav,
                                sample_rate_hz=int(sr_val or 44100),
                                duration_ms=dur_ms,
                                elapsed_item_s=time.monotonic() - t0,
                            )
                            if not ok:
                                break
                            heartbeat.update(completed=len(results))
                        except Exception as exc:
                            code = "E_CUDA_OOM" if is_cuda_oom(exc) else "E_SYNTHESIS_FAILED"
                            if code == "E_CUDA_OOM":
                                cleanup_gpu_memory()
                            errors.append(
                                {
                                    "job_id": job_id,
                                    "code": code,
                                    "message": str(exc),
                                    "retryable": code == "E_CUDA_OOM",
                                }
                            )
            finally:
                del model
                del processor
                cleanup_gpu_memory()
        else:
            raise ValueError(f"Unsupported engine_id in batch runner: {engine_id!r}")

        if run_asr and results:
            run_optional_asr_check(
                results=results,
                audio_dir=audio_dir,
                asr_model_id=asr_model,
                dry_run=dry_run,
                heartbeat=heartbeat,
            )

        heartbeat.emit("cleanup")
        cleanup_gpu_memory()
        _g_after, vram_after_cleanup_mb, _f_after = query_nvidia_smi()

        if errors and not results:
            status = "error"
        elif partial_triggered or errors or (len(results) < total_work):
            status = "partial"
        else:
            status = "ok"

        duration_s = round(time.monotonic() - started_at, 3)
        telemetry = {
            "duration_s": duration_s,
            "gpu_name": gpu_name,
            "vram_peak_mb": int(vram_peak_mb),
            "vram_after_cleanup_mb": int(vram_after_cleanup_mb),
            "completed_count": len(results),
            "failed_count": len(errors),
        }
        result_doc = {
            "version": version,
            "project": project,
            "request_id": request_id,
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
            staged_files=staged_files,
        )
        heartbeat.emit("done")

        summary = {
            "version": version,
            "project": project,
            "request_id": request_id,
            "status": status,
            "engine_id": engine_id,
            "output_zip": str(output_zip),
            "completed_count": len(results),
            "failed_count": len(errors),
            "duration_s": duration_s,
        }
        with _PRINT_LOCK:
            print(f"{RESULT_MARKER} {json.dumps(summary, separators=(',', ':'))}", flush=True)
        return 0 if status in ("ok", "partial") else 1
    finally:
        heartbeat.stop()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
'''


def build_single_file_batch_script(
    batch_request: BatchRequest,
    output_script_path: Path,
    *,
    max_script_bytes: int = DEFAULT_MAX_SCRIPT_BYTES,
) -> GeneratedBatchScript:
    """Generate one portable self-contained GPU batch runner script (<= 950 KB)."""
    if max_script_bytes < 10_000:
        raise ValueError(f"max_script_bytes must be >= 10000, got {max_script_bytes}")

    payload_bytes = canonical_json(batch_request.to_payload()).encode("utf-8")
    compressed = zlib.compress(payload_bytes, level=9)
    encoded_b64 = base64.b64encode(compressed).decode("ascii")
    wrapped_b64 = "\n".join(textwrap.wrap(encoded_b64, width=88))

    script_source = _BATCH_RUNNER_TEMPLATE.replace("__PAYLOAD_ZLIB_B64__", wrapped_b64)
    try:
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
        extract_root = Path(raw_tmp).resolve()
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
            payload = json.loads(result_json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BatchIngestError(f"Failed to parse result.json: {exc}") from exc

        if not isinstance(payload, dict):
            raise BatchIngestError("result.json must decode to a JSON object")

        version = payload.get("version")
        if version != BATCH_SCHEMA_VERSION:
            raise BatchIngestError(
                f"Unsupported result.json version {version!r}; expected {BATCH_SCHEMA_VERSION}"
            )

        project_slug = str(payload.get("project") or "")
        if project_slug != expected_project:
            raise BatchIngestError(
                f"result.json project {project_slug!r} does not match expected {expected_project!r}"
            )

        request_id = str(payload.get("request_id") or "").strip()
        if not request_id:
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

        # Phase 1: Validate every result item, verify SHA-256, decode via FFmpeg, stage WAVs.
        # Any integrity or decode error aborts BEFORE mutating SQLite!
        decoded_dir = extract_root / "_decoded_wav"
        decoded_dir.mkdir(parents=True, exist_ok=True)
        resolved_tools = ffmpeg_tools or FFmpegTools.resolve()

        staged_records: list[dict[str, Any]] = []
        skipped_count = 0

        for entry in raw_results:
            if not isinstance(entry, dict):
                raise BatchIngestError("Every entry in result.json 'results' must be an object")
            job_id = str(entry.get("job_id") or "").strip()
            audio_rel_path = str(entry.get("audio_rel_path") or "").strip()
            expected_sha = str(entry.get("sha256") or "").strip().lower()
            item_cache_key = str(entry.get("cache_key") or "").strip()

            if not job_id:
                raise BatchIngestError("Result entry missing 'job_id'")
            if not _SHA256_HEX_RE.fullmatch(expected_sha):
                raise BatchIntegrityError(
                    f"Result entry {job_id!r} has invalid SHA-256 hex digest: {expected_sha!r}"
                )

            extracted_audio = _resolve_extracted_audio_path(extract_root, audio_rel_path)
            actual_sha = sha256_file(extracted_audio).lower()
            if actual_sha != expected_sha:
                raise BatchIntegrityError(
                    f"SHA-256 mismatch for {audio_rel_path!r} (job {job_id}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )

            job_row = db.fetchone(
                "SELECT id, state, cache_key FROM render_job WHERE id = ? AND project_id = ?",
                (job_id, project_id),
            )
            if job_row is None:
                skipped_count += 1
                continue

            row_cache_key = str(job_row["cache_key"])
            if item_cache_key and row_cache_key and item_cache_key != row_cache_key:
                raise BatchIntegrityError(
                    f"Cache key mismatch for render_job {job_id!r}: "
                    f"expected {row_cache_key}, got {item_cache_key}"
                )

            if str(job_row["state"]) in (JobState.APPROVED.value, JobState.CANCELLED.value):
                skipped_count += 1
                continue

            decoded_wav = decoded_dir / f"{uuid.uuid4().hex}_{job_id}.wav"
            decode_to_wav(extracted_audio, decoded_wav, tools=resolved_tools)
            probed = probe_audio(decoded_wav, tools=resolved_tools)
            stored = artifact_store.store_file("masters", decoded_wav, ext="wav")

            staged_records.append(
                {
                    "job_id": job_id,
                    "stored": stored,
                    "sample_rate_hz": probed.sample_rate_hz,
                    "channels": probed.channels,
                    "duration_ms": probed.duration_ms,
                }
            )

        # Phase 2: Commit all artifact rows and render_job transitions atomically.
        now = utc_now_iso()
        artifact_ids: list[str] = []
        completed_job_ids: list[str] = []
        failed_job_ids: list[str] = []

        with db.transaction():
            for rec in staged_records:
                stored = rec["stored"]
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
                        int(rec["sample_rate_hz"]),
                        int(rec["channels"]),
                        int(rec["duration_ms"]),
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
                      AND state NOT IN (?, ?)
                    """,
                    (
                        JobState.SUCCEEDED.value,
                        artifact_id,
                        now,
                        rec["job_id"],
                        project_id,
                        JobState.APPROVED.value,
                        JobState.CANCELLED.value,
                    ),
                )
                if cur.rowcount == 1:
                    artifact_ids.append(artifact_id)
                    completed_job_ids.append(str(rec["job_id"]))
                else:
                    skipped_count += 1

            for err_entry in raw_errors:
                if not isinstance(err_entry, dict):
                    continue
                err_job_id = str(err_entry.get("job_id") or "").strip()
                if not err_job_id:
                    continue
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
                      AND state IN (?, ?)
                    """,
                    (
                        JobState.FAILED.value,
                        err_code,
                        err_msg,
                        now,
                        err_job_id,
                        project_id,
                        JobState.PENDING.value,
                        JobState.RUNNING.value,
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
