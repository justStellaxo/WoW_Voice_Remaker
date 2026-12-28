"""Exclusive-GPU VRAM scheduler with independent CPU-only worker slot tracking."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from wow_voice_remaker.domain import InsufficientVramError, WorkerError, utc_now_iso
from wow_voice_remaker.workers.gpu_probe import GpuProbe, GpuTelemetry

DEFAULT_SAFETY_MARGIN_MB: int = 1536


class GpuWorkloadKind(StrEnum):
    NONE = "none"
    TEXT = "text"
    TTS = "tts"
    ASR = "asr"


@dataclass(frozen=True, slots=True)
class GpuLease:
    """Active exclusive GPU lease held by a single workload."""

    lease_id: str
    owner: GpuWorkloadKind
    workload_id: str
    required_vram_mb: int
    measured_free_before_mb: int
    acquired_at: str


@dataclass(frozen=True, slots=True)
class CpuSlotLease:
    """Concurrent CPU-only worker slot (e.g., FFmpeg mastering/encoding) independent of GPU."""

    slot_id: str
    task_name: str
    acquired_at: str


@dataclass(frozen=True, slots=True)
class SchedulerEvent:
    """Structured audit entry for scheduler transitions."""

    action: str
    owner: str
    workload_id: str
    details: dict[str, Any]
    timestamp: str


class VramScheduler:
    """Coordinates exclusive GPU ownership (`none | text | tts | asr`) on 24 GB-class cards.

    Enforces `drain -> unload -> measure free VRAM -> acquire` before launching any GPU
    workload, while allowing CPU-only tasks (such as FFmpeg mastering) to run concurrently.
    """

    def __init__(
        self,
        gpu_probe: GpuProbe,
        *,
        safety_margin_mb: int = DEFAULT_SAFETY_MARGIN_MB,
        max_cpu_slots: int = 4,
    ) -> None:
        if safety_margin_mb < 0:
            raise ValueError("safety_margin_mb must be >= 0")
        if max_cpu_slots < 1:
            raise ValueError("max_cpu_slots must be >= 1")
        self._gpu_probe = gpu_probe
        self._safety_margin_mb = int(safety_margin_mb)
        self._max_cpu_slots = int(max_cpu_slots)

        self._gpu_lock = threading.RLock()
        self._cpu_lock = threading.Lock()

        self._current_lease: GpuLease | None = None
        self._active_drain_cb: Callable[[], None] | None = None
        self._active_unload_cb: Callable[[], None] | None = None

        self._registered_drain: dict[GpuWorkloadKind, Callable[[], None]] = {}
        self._registered_unload: dict[GpuWorkloadKind, Callable[[], None]] = {}

        self._cpu_slots: dict[str, CpuSlotLease] = {}
        self._events: list[SchedulerEvent] = []

    @property
    def safety_margin_mb(self) -> int:
        return self._safety_margin_mb

    @property
    def max_cpu_slots(self) -> int:
        return self._max_cpu_slots

    @property
    def current_owner(self) -> GpuWorkloadKind:
        with self._gpu_lock:
            if self._current_lease is not None:
                return self._current_lease.owner
            return GpuWorkloadKind.NONE

    @property
    def current_lease(self) -> GpuLease | None:
        with self._gpu_lock:
            return self._current_lease

    @property
    def active_cpu_slots(self) -> tuple[CpuSlotLease, ...]:
        with self._cpu_lock:
            return tuple(self._cpu_slots.values())

    @property
    def events(self) -> tuple[SchedulerEvent, ...]:
        with self._gpu_lock:
            return tuple(self._events)

    def _record_event(
        self,
        action: str,
        owner: GpuWorkloadKind,
        workload_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._events.append(
            SchedulerEvent(
                action=action,
                owner=owner.value,
                workload_id=workload_id,
                details=dict(details or {}),
                timestamp=utc_now_iso(),
            )
        )

    @staticmethod
    def _coerce_owner(owner: GpuWorkloadKind | str) -> GpuWorkloadKind:
        if isinstance(owner, GpuWorkloadKind):
            return owner
        return GpuWorkloadKind(str(owner).strip().lower())

    def register_unload_callback(
        self,
        owner: GpuWorkloadKind | str,
        unload_callback: Callable[[], None],
        *,
        drain_callback: Callable[[], None] | None = None,
    ) -> None:
        """Register default drain and unload callbacks for a GPU workload kind."""
        kind = self._coerce_owner(owner)
        if kind == GpuWorkloadKind.NONE:
            raise ValueError("Cannot register unload callback for GpuWorkloadKind.NONE")
        with self._gpu_lock:
            self._registered_unload[kind] = unload_callback
            if drain_callback is not None:
                self._registered_drain[kind] = drain_callback

    def unregister_unload_callback(self, owner: GpuWorkloadKind | str) -> None:
        kind = self._coerce_owner(owner)
        with self._gpu_lock:
            self._registered_unload.pop(kind, None)
            self._registered_drain.pop(kind, None)

    def probe_gpu(self) -> GpuTelemetry:
        return self._gpu_probe.sample()

    def _evict_current_owner_locked(self, *, run_callbacks: bool = True) -> None:
        lease = self._current_lease
        if lease is None:
            return
        drain_cb = self._active_drain_cb or self._registered_drain.get(lease.owner)
        unload_cb = self._active_unload_cb or self._registered_unload.get(lease.owner)

        if run_callbacks:
            self._record_event(
                "drain", lease.owner, lease.workload_id, {"lease_id": lease.lease_id}
            )
            if drain_cb is not None:
                drain_cb()

            self._record_event(
                "unload", lease.owner, lease.workload_id, {"lease_id": lease.lease_id}
            )
            if unload_cb is not None:
                unload_cb()

        self._current_lease = None
        self._active_drain_cb = None
        self._active_unload_cb = None

    def acquire_gpu(
        self,
        owner: GpuWorkloadKind | str,
        *,
        workload_id: str,
        required_vram_mb: int,
        drain_callback: Callable[[], None] | None = None,
        unload_callback: Callable[[], None] | None = None,
    ) -> GpuLease:
        """Acquire exclusive GPU lease after draining/unloading prior owner and probing VRAM."""
        kind = self._coerce_owner(owner)
        if kind == GpuWorkloadKind.NONE:
            raise ValueError("Requested GPU owner cannot be 'none'")
        if required_vram_mb < 0:
            raise ValueError("required_vram_mb must be >= 0")

        with self._gpu_lock:
            if self._current_lease is not None:
                self._evict_current_owner_locked(run_callbacks=True)

            telemetry = self._gpu_probe.sample()
            self._record_event(
                "probe",
                kind,
                workload_id,
                {
                    "available": telemetry.available,
                    "vram_free_mb": telemetry.vram_free_mb,
                    "vram_used_mb": telemetry.vram_used_mb,
                    "vram_total_mb": telemetry.vram_total_mb,
                },
            )

            needed_total = int(required_vram_mb) + self._safety_margin_mb
            if not telemetry.available:
                self._record_event(
                    "rejected",
                    kind,
                    workload_id,
                    {"reason": "gpu_unavailable", "required_mb": required_vram_mb},
                )
                raise InsufficientVramError(
                    f"Cannot acquire GPU for {workload_id!r} ({kind.value}): no GPU detected. "
                    "Use a CPU/synthetic provider or run on a CUDA-capable host.",
                    measured_free_mb=0,
                    required_mb=int(required_vram_mb),
                    safety_margin_mb=self._safety_margin_mb,
                )

            if telemetry.vram_free_mb < needed_total:
                self._record_event(
                    "rejected",
                    kind,
                    workload_id,
                    {
                        "reason": "insufficient_vram",
                        "measured_free_mb": telemetry.vram_free_mb,
                        "required_mb": int(required_vram_mb),
                        "safety_margin_mb": self._safety_margin_mb,
                    },
                )
                raise InsufficientVramError(
                    f"Insufficient free GPU VRAM for {workload_id!r} ({kind.value}): "
                    f"measured {telemetry.vram_free_mb} MB free on {telemetry.gpu_name or 'GPU'}, "
                    f"need {int(required_vram_mb)} MB + {self._safety_margin_mb} MB safety margin "
                    f"({needed_total} MB total). "
                    "Close other GPU applications or pick a smaller model.",
                    measured_free_mb=telemetry.vram_free_mb,
                    required_mb=int(required_vram_mb),
                    safety_margin_mb=self._safety_margin_mb,
                )

            lease = GpuLease(
                lease_id=f"gpu-{uuid.uuid4().hex[:12]}",
                owner=kind,
                workload_id=workload_id,
                required_vram_mb=int(required_vram_mb),
                measured_free_before_mb=telemetry.vram_free_mb,
                acquired_at=utc_now_iso(),
            )
            self._current_lease = lease
            self._active_drain_cb = drain_callback
            self._active_unload_cb = unload_callback
            self._record_event(
                "acquire",
                kind,
                workload_id,
                {
                    "lease_id": lease.lease_id,
                    "required_mb": int(required_vram_mb),
                    "measured_free_before_mb": telemetry.vram_free_mb,
                },
            )
            return lease

    def release_gpu(
        self,
        lease_id: str | None = None,
        *,
        unload: bool = True,
    ) -> None:
        """Release the active GPU lease and optionally invoke drain/unload callbacks."""
        with self._gpu_lock:
            lease = self._current_lease
            if lease is None:
                return
            if lease_id is not None and lease.lease_id != lease_id:
                raise WorkerError(
                    "E_INVALID_PARAMS",
                    f"Cannot release GPU lease {lease_id!r}; active lease is {lease.lease_id!r}",
                    retryable=False,
                )
            self._evict_current_owner_locked(run_callbacks=unload)
            self._record_event(
                "release", lease.owner, lease.workload_id, {"lease_id": lease.lease_id}
            )

    @contextmanager
    def gpu_lease(
        self,
        owner: GpuWorkloadKind | str,
        *,
        workload_id: str,
        required_vram_mb: int,
        drain_callback: Callable[[], None] | None = None,
        unload_callback: Callable[[], None] | None = None,
        unload_on_exit: bool = True,
    ) -> Iterator[GpuLease]:
        lease = self.acquire_gpu(
            owner,
            workload_id=workload_id,
            required_vram_mb=required_vram_mb,
            drain_callback=drain_callback,
            unload_callback=unload_callback,
        )
        try:
            yield lease
        finally:
            # A handoff can replace the lease while the context is finishing.
            with self._gpu_lock:
                if self._current_lease is lease:
                    self.release_gpu(lease.lease_id, unload=unload_on_exit)

    def acquire_cpu_slot(self, task_name: str) -> CpuSlotLease:
        """Acquire a CPU-only worker slot without blocking on the GPU lease."""
        with self._cpu_lock:
            if len(self._cpu_slots) >= self._max_cpu_slots:
                raise WorkerError(
                    "E_INVALID_PARAMS",
                    f"All {self._max_cpu_slots} CPU worker slots are currently busy",
                    retryable=True,
                    details={"max_cpu_slots": self._max_cpu_slots},
                )
            slot = CpuSlotLease(
                slot_id=f"cpu-{uuid.uuid4().hex[:12]}",
                task_name=task_name,
                acquired_at=utc_now_iso(),
            )
            self._cpu_slots[slot.slot_id] = slot
            return slot

    def release_cpu_slot(self, slot_id: str) -> None:
        with self._cpu_lock:
            self._cpu_slots.pop(slot_id, None)

    @contextmanager
    def cpu_slot(self, task_name: str) -> Iterator[CpuSlotLease]:
        slot = self.acquire_cpu_slot(task_name)
        try:
            yield slot
        finally:
            self.release_cpu_slot(slot.slot_id)

    def status_snapshot(self) -> dict[str, Any]:
        with self._gpu_lock:
            lease = self._current_lease
            owner = lease.owner.value if lease is not None else GpuWorkloadKind.NONE.value
            workload = lease.workload_id if lease is not None else None
        with self._cpu_lock:
            cpu_tasks = [s.task_name for s in self._cpu_slots.values()]
        return {
            "gpu_owner": owner,
            "gpu_workload_id": workload,
            "safety_margin_mb": self._safety_margin_mb,
            "active_cpu_slots": len(cpu_tasks),
            "max_cpu_slots": self._max_cpu_slots,
            "cpu_tasks": cpu_tasks,
        }
