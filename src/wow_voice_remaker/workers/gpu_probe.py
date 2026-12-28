"""GPU telemetry probes (`NvidiaSmiGpuProbe` and deterministic `MockGpuProbe`)."""

from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    """Point-in-time GPU availability and VRAM measurements in MiB."""

    available: bool
    gpu_name: str | None
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "gpu_name": self.gpu_name,
            "vram_total_mb": self.vram_total_mb,
            "vram_used_mb": self.vram_used_mb,
            "vram_free_mb": self.vram_free_mb,
        }


@runtime_checkable
class GpuProbe(Protocol):
    """Protocol for querying live or mocked GPU VRAM telemetry."""

    def sample(self) -> GpuTelemetry: ...


class NvidiaSmiGpuProbe:
    """Queries `nvidia-smi` safely without shell invocation; gracefully unavailable on CPU hosts."""

    def __init__(
        self,
        *,
        nvidia_smi_path: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._nvidia_smi_path = nvidia_smi_path
        self._timeout_s = float(timeout_s)

    @staticmethod
    def _unavailable() -> GpuTelemetry:
        return GpuTelemetry(
            available=False,
            gpu_name=None,
            vram_total_mb=0,
            vram_used_mb=0,
            vram_free_mb=0,
        )

    def sample(self) -> GpuTelemetry:
        binary = self._nvidia_smi_path or shutil.which("nvidia-smi")
        if not binary:
            return self._unavailable()
        cmd = [
            binary,
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
                check=False,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError):
            return self._unavailable()

        if completed.returncode != 0:
            return self._unavailable()

        for line in completed.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            try:
                gpu_name = parts[0] or "Unknown NVIDIA GPU"
                total_mb = int(float(parts[1]))
                used_mb = int(float(parts[2]))
                free_mb = int(float(parts[3]))
            except ValueError:
                continue
            return GpuTelemetry(
                available=True,
                gpu_name=gpu_name,
                vram_total_mb=max(0, total_mb),
                vram_used_mb=max(0, used_mb),
                vram_free_mb=max(0, free_mb),
            )
        return self._unavailable()


class MockGpuProbe:
    """Mutable deterministic GpuProbe for CPU-only VRAM scheduler tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        gpu_name: str | None = "NVIDIA GeForce RTX 4090",
        vram_total_mb: int = 24576,
        vram_used_mb: int = 512,
        vram_free_mb: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._available = bool(available)
        self._gpu_name = gpu_name if available else None
        self._vram_total_mb = max(0, int(vram_total_mb)) if available else 0
        self._vram_used_mb = max(0, int(vram_used_mb)) if available else 0
        if vram_free_mb is None:
            self._vram_free_mb = max(0, self._vram_total_mb - self._vram_used_mb)
        else:
            self._vram_free_mb = max(0, int(vram_free_mb)) if available else 0
        self._sample_count = 0

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._sample_count

    def sample(self) -> GpuTelemetry:
        with self._lock:
            self._sample_count += 1
            if not self._available:
                return GpuTelemetry(
                    available=False,
                    gpu_name=None,
                    vram_total_mb=0,
                    vram_used_mb=0,
                    vram_free_mb=0,
                )
            return GpuTelemetry(
                available=True,
                gpu_name=self._gpu_name,
                vram_total_mb=self._vram_total_mb,
                vram_used_mb=self._vram_used_mb,
                vram_free_mb=self._vram_free_mb,
            )

    def set_usage(
        self,
        *,
        vram_used_mb: int,
        vram_free_mb: int | None = None,
    ) -> None:
        with self._lock:
            self._vram_used_mb = max(0, min(self._vram_total_mb, int(vram_used_mb)))
            if vram_free_mb is None:
                self._vram_free_mb = max(0, self._vram_total_mb - self._vram_used_mb)
            else:
                self._vram_free_mb = max(0, int(vram_free_mb))

    def allocate_mb(self, amount_mb: int) -> None:
        with self._lock:
            new_used = min(self._vram_total_mb, self._vram_used_mb + max(0, int(amount_mb)))
            self._vram_used_mb = new_used
            self._vram_free_mb = max(0, self._vram_total_mb - new_used)

    def release_mb(self, amount_mb: int) -> None:
        with self._lock:
            new_used = max(0, self._vram_used_mb - max(0, int(amount_mb)))
            self._vram_used_mb = new_used
            self._vram_free_mb = max(0, self._vram_total_mb - new_used)

    def set_available(self, available: bool, *, gpu_name: str | None = None) -> None:
        with self._lock:
            self._available = bool(available)
            if gpu_name is not None:
                self._gpu_name = gpu_name
            elif not available:
                self._gpu_name = None
