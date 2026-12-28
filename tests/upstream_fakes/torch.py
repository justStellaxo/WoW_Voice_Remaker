"""The parts of torch used by the MOSS-TTS and OmniVoice workers, without any inference."""

from __future__ import annotations

import types
from contextlib import nullcontext

bfloat16, float16, float32 = "bfloat16", "float16", "float32"
seeds: list[int] = []
no_grad = nullcontext


def manual_seed(seed: int) -> None:
    seeds.append(seed)


class OutOfMemoryError(RuntimeError):
    pass


class Tensor:
    """Nested lists with the few tensor methods the workers call."""

    def __init__(self, data, device="cpu"):
        self.data, self.device = data, device

    @property
    def shape(self):
        sizes, value = [], self.data
        while isinstance(value, list):
            sizes.append(len(value))
            value = value[0] if value else None
        return tuple(sizes)

    @property
    def ndim(self):
        return len(self.shape)

    def to(self, device):
        return Tensor(self.data, device)

    def mean(self, dim):
        assert dim == 0 and self.ndim == 2
        return Tensor([sum(column) / len(column) for column in zip(*self.data, strict=True)])

    def detach(self):
        return self

    def cpu(self):
        return self.to("cpu")

    def tolist(self):
        return self.data


class Module:
    """Forward pre-hooks run on each call, as in torch.nn.Module."""

    def __init__(self):
        self.hooks: dict[int, object] = {}
        self.on_step = None
        self.steps = 0
        self.device = "cpu"

    def register_forward_pre_hook(self, hook):
        key = len(self.hooks)
        self.hooks[key] = hook
        return types.SimpleNamespace(remove=lambda: self.hooks.pop(key))

    def __call__(self):
        for hook in tuple(self.hooks.values()):
            hook(self, ())
        self.steps += 1
        if self.on_step is not None:
            self.on_step()

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.training = False
        return self


cudnn_enabled: list[bool] = []
backends = types.SimpleNamespace(
    cuda=types.SimpleNamespace(enable_cudnn_sdp=cudnn_enabled.append)
)
cache_clears: list[bool] = []
cuda = types.SimpleNamespace(
    is_available=lambda: True,
    empty_cache=lambda: cache_clears.append(True),
    ipc_collect=lambda: None,
    max_memory_allocated=lambda: 1234 * 1024 * 1024,
    get_device_capability=lambda device=None: (8, 9),
    OutOfMemoryError=OutOfMemoryError,
)
