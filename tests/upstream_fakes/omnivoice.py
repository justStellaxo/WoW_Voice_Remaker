"""The omnivoice 0.2.1 interface used by the worker."""

from __future__ import annotations

import os
import random
from pathlib import Path

import torch

models: list[OmniVoice] = []
# Set by tests: "" or "oom".
mode = ""

_CATEGORIES = (
    {"male", "female"},
    {"child", "teenager", "young adult", "middle-aged", "elderly"},
    {"very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"},
    {"whisper"},
    {f"{name} accent" for name in (
        "american", "british", "australian", "chinese", "canadian", "indian", "korean",
        "portuguese", "russian", "japanese",
    )},
)


class OmniVoice(torch.Module):
    sampling_rate = 24000

    @classmethod
    def from_pretrained(cls, path, *, device_map=None, dtype=None):
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert Path(path).is_dir(), "a hub id would be downloaded"
        random.random()
        model = cls()
        model.load_options = {"path": path, "device_map": device_map, "dtype": dtype}
        model.calls = []
        models.append(model)
        return model

    def generate(
        self, text, language=None, ref_text=None, ref_audio=None, voice_clone_prompt=None,
        instruct=None, duration=None, speed=None, generation_config=None, normalize_text=False,
        **kwargs,
    ):
        assert not kwargs
        assert ref_audio is None or ref_text, "upstream would load a hosted Whisper model"
        items = instruct.split(", ") if instruct else []
        for item in items:
            if not any(item in category for category in _CATEGORIES):
                raise ValueError(f"Unsupported instruct items found in {instruct}")
        assert all(len(category.intersection(items)) <= 1 for category in _CATEGORIES)
        self.calls.append({key: value for key, value in locals().items() if key in (
            "text", "language", "ref_text", "ref_audio", "instruct", "speed",
        )})
        if mode == "oom":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        for _ in range(4):
            self()
        return [torch.Tensor([random.random() / 2] * 2400)]
