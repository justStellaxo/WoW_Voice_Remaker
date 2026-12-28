"""JSON-Lines stdio RPC v1.0 protocol framing, helpers, and standardized error codes."""

from __future__ import annotations

import json
from typing import Any

from wow_voice_remaker.domain import WorkerError

PROTOCOL_VERSION: str = "1.0"
MAX_FRAME_BYTES: int = 4 * 1024 * 1024  # 4 MiB

# Standardized error codes (docs/IMPLEMENTATION_PLAN.md Section 3.3)
E_PROTOCOL_VERSION: str = "E_PROTOCOL_VERSION"
E_INVALID_PARAMS: str = "E_INVALID_PARAMS"
E_UNSUPPORTED_CAPABILITY: str = "E_UNSUPPORTED_CAPABILITY"
E_CUDA_OOM: str = "E_CUDA_OOM"
E_MODEL_LOAD: str = "E_MODEL_LOAD"
E_SYNTHESIS_FAILED: str = "E_SYNTHESIS_FAILED"
E_TRANSCRIPTION_FAILED: str = "E_TRANSCRIPTION_FAILED"
E_CANCELLED: str = "E_CANCELLED"
E_TIMEOUT: str = "E_TIMEOUT"
E_WORKER_CRASHED: str = "E_WORKER_CRASHED"
E_MALFORMED_FRAME: str = "E_MALFORMED_FRAME"

STANDARD_ERROR_CODES: frozenset[str] = frozenset(
    {
        E_PROTOCOL_VERSION,
        E_INVALID_PARAMS,
        E_UNSUPPORTED_CAPABILITY,
        E_CUDA_OOM,
        E_MODEL_LOAD,
        E_SYNTHESIS_FAILED,
        E_TRANSCRIPTION_FAILED,
        E_CANCELLED,
        E_TIMEOUT,
        E_WORKER_CRASHED,
        E_MALFORMED_FRAME,
    }
)


def make_request(
    request_id: str,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a v1.0 JSON-Lines RPC request frame."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "id": request_id,
        "method": method,
        "params": dict(params or {}),
    }


def make_success(
    request_id: str,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a v1.0 JSON-Lines RPC success response frame."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "id": request_id,
        "ok": True,
        "result": dict(result or {}),
    }


def make_error(
    request_id: str | None,
    code: str,
    message: str,
    *,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a v1.0 JSON-Lines RPC error response frame."""
    return {
        "protocol_version": PROTOCOL_VERSION,
        "id": request_id,
        "ok": False,
        "error": {
            "code": code,
            "message": message,
            "retryable": bool(retryable),
            "details": dict(details or {}),
        },
    }


def make_progress(
    job_id: str,
    percent: int | float,
    stage: str,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a v1.0 JSON-Lines progress notification frame (`id: null`)."""
    data: dict[str, Any] = {
        "job_id": job_id,
        "percent": percent,
        "stage": stage,
    }
    if extra:
        data.update(extra)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "id": None,
        "event": "progress",
        "data": data,
    }


def encode_frame(
    payload: dict[str, Any],
    *,
    max_bytes: int = MAX_FRAME_BYTES,
) -> bytes:
    """Serialize a protocol frame to newline-delimited UTF-8 JSON bytes."""
    if not isinstance(payload, dict):
        raise WorkerError(
            E_MALFORMED_FRAME,
            f"Protocol frame must be a dict, got {type(payload).__name__}",
            retryable=False,
        )
    try:
        serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        encoded = (serialized + "\n").encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise WorkerError(
            E_MALFORMED_FRAME,
            "Protocol frame cannot be encoded as UTF-8 JSON",
            retryable=False,
        ) from exc
    if len(encoded) > max_bytes:
        raise WorkerError(
            E_MALFORMED_FRAME,
            f"Encoded protocol frame exceeds MAX_FRAME_BYTES ({len(encoded)} > {max_bytes})",
            retryable=False,
            details={"frame_bytes": len(encoded), "max_bytes": max_bytes},
        )
    return encoded


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-standard JSON number")


def decode_frame(
    raw: bytes | str,
    *,
    max_bytes: int = MAX_FRAME_BYTES,
    validate_version: bool = True,
) -> dict[str, Any]:
    """Decode and validate a newline-delimited JSON-Lines protocol frame."""
    if isinstance(raw, bytes):
        if len(raw) > max_bytes:
            raise WorkerError(
                E_MALFORMED_FRAME,
                f"Received frame exceeds MAX_FRAME_BYTES ({len(raw)} > {max_bytes})",
                retryable=False,
                details={"frame_bytes": len(raw), "max_bytes": max_bytes},
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkerError(
                E_MALFORMED_FRAME,
                f"Received non-UTF-8 frame bytes: {exc}",
                retryable=False,
            ) from exc
    else:
        try:
            raw_len = len(raw.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise WorkerError(E_MALFORMED_FRAME, "Invalid UTF-8 text") from exc
        if raw_len > max_bytes:
            raise WorkerError(
                E_MALFORMED_FRAME,
                f"Received frame exceeds MAX_FRAME_BYTES ({raw_len} > {max_bytes})",
                retryable=False,
                details={"frame_bytes": raw_len, "max_bytes": max_bytes},
            )
        text = raw

    stripped = text.strip()
    if not stripped:
        raise WorkerError(E_MALFORMED_FRAME, "Received empty protocol frame", retryable=False)

    try:
        obj = json.loads(stripped, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise WorkerError(
            E_MALFORMED_FRAME,
            "Malformed JSON frame",
            retryable=False,
        ) from exc

    if not isinstance(obj, dict):
        raise WorkerError(
            E_MALFORMED_FRAME,
            f"Protocol frame must decode to JSON object, got {type(obj).__name__}",
            retryable=False,
        )

    version = obj.get("protocol_version")
    if not isinstance(version, str) or not version:
        raise WorkerError(
            E_MALFORMED_FRAME,
            "Protocol frame missing string 'protocol_version'",
            retryable=False,
        )
    if validate_version and version != PROTOCOL_VERSION:
        raise WorkerError(
            E_PROTOCOL_VERSION,
            f"Unsupported protocol_version {version!r}; expected {PROTOCOL_VERSION!r}",
            retryable=False,
            details={"received_version": version, "expected_version": PROTOCOL_VERSION},
        )
    return obj


def is_progress_event(frame: dict[str, Any]) -> bool:
    return frame.get("id") is None and frame.get("event") == "progress"


def is_response(frame: dict[str, Any]) -> bool:
    return isinstance(frame.get("ok"), bool) and isinstance(frame.get("id"), str)


def is_request(frame: dict[str, Any]) -> bool:
    return isinstance(frame.get("method"), str) and isinstance(frame.get("id"), str)


def error_from_response(frame: dict[str, Any]) -> WorkerError:
    """Convert an `ok: false` RPC frame into a typed WorkerError."""
    err = frame.get("error")
    if not isinstance(err, dict):
        return WorkerError(
            E_MALFORMED_FRAME,
            "Error frame missing 'error' object",
            retryable=False,
        )
    code = str(err.get("code") or E_SYNTHESIS_FAILED)
    message = str(err.get("message") or "Unknown worker error")
    retryable = err.get("retryable", False)
    if not isinstance(retryable, bool):
        return WorkerError(E_MALFORMED_FRAME, "Error field 'retryable' must be boolean")
    details = err.get("details")
    return WorkerError(
        code,
        message,
        retryable=retryable,
        details=details if isinstance(details, dict) else {},
    )
