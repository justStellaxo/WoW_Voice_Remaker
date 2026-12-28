"""Managed subprocess workers, JSON-Lines stdio RPC v1.0, GPU probes, and VRAM scheduler."""

from __future__ import annotations

from wow_voice_remaker.workers.gpu_probe import (
    GpuProbe,
    GpuTelemetry,
    MockGpuProbe,
    NvidiaSmiGpuProbe,
)
from wow_voice_remaker.workers.protocol import (
    E_CANCELLED,
    E_CUDA_OOM,
    E_INVALID_PARAMS,
    E_MALFORMED_FRAME,
    E_MODEL_LOAD,
    E_PROTOCOL_VERSION,
    E_SYNTHESIS_FAILED,
    E_TIMEOUT,
    E_UNSUPPORTED_CAPABILITY,
    E_WORKER_CRASHED,
    MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
    STANDARD_ERROR_CODES,
    decode_frame,
    encode_frame,
    make_error,
    make_progress,
    make_request,
    make_success,
)
from wow_voice_remaker.workers.supervisor import SubprocessTTSProvider, WorkerSupervisor
from wow_voice_remaker.workers.vram_scheduler import (
    DEFAULT_SAFETY_MARGIN_MB,
    CpuSlotLease,
    GpuLease,
    GpuWorkloadKind,
    SchedulerEvent,
    VramScheduler,
)

__all__ = [
    "CpuSlotLease",
    "DEFAULT_SAFETY_MARGIN_MB",
    "E_CANCELLED",
    "E_CUDA_OOM",
    "E_INVALID_PARAMS",
    "E_MALFORMED_FRAME",
    "E_MODEL_LOAD",
    "E_PROTOCOL_VERSION",
    "E_SYNTHESIS_FAILED",
    "E_TIMEOUT",
    "E_UNSUPPORTED_CAPABILITY",
    "E_WORKER_CRASHED",
    "GpuLease",
    "GpuProbe",
    "GpuTelemetry",
    "GpuWorkloadKind",
    "MAX_FRAME_BYTES",
    "MockGpuProbe",
    "NvidiaSmiGpuProbe",
    "PROTOCOL_VERSION",
    "STANDARD_ERROR_CODES",
    "SchedulerEvent",
    "SubprocessTTSProvider",
    "VramScheduler",
    "WorkerSupervisor",
    "decode_frame",
    "encode_frame",
    "make_error",
    "make_progress",
    "make_request",
    "make_success",
]
