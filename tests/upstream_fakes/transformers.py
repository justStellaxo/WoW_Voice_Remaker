"""AutoProcessor and AutoModel as the MOSS checkpoints extend them through remote code.

The `variant` key in the fixture's config.json selects the checkpoint family.
"""

from __future__ import annotations

import json
import os
import random
import types
from pathlib import Path

import torch

loads: list[tuple[str, dict]] = []
processors: list[Processor] = []
models: list[Model] = []
# Set by tests: "", "oom", "load_oom", "truncated", "empty" or "two_segments".
mode = ""
STEPS = 4


def _variant(path):
    return json.loads((Path(path) / "config.json").read_text("utf-8"))["variant"]


class Processor:
    def __init__(self, variant, codec):
        self.variant = variant
        self.audio_tokenizer = codec
        rate = 48000 if variant == "local" else 24000
        self.model_config = types.SimpleNamespace(sampling_rate=rate)
        self.messages: list[dict] = []
        if variant == "voice-generator":
            self.build_user_message = self._build_voice_generator_message

    @staticmethod
    def build_user_message(
        text=None, reference=None, instruction=None, tokens=None, quality=None, sound_event=None,
        ambient_sound=None, language=None,
    ):
        assert reference is None or (isinstance(reference, list) and len(reference) == 1)
        return {"role": "user", **locals()}

    @staticmethod
    def _build_voice_generator_message(
        text=None, reference=None, instruction=None, tokens=None, quality=None, sound_event=None,
        ambient_sound=None, language=None, normalize=False,
    ):
        return {"role": "user", **locals()}

    def __call__(self, conversations, mode="generation"):
        assert mode == "generation"
        ((message,),) = conversations
        self.messages.append(message)
        # Batch, prompt rows, channels.
        rows = [[0, 0]] * 5
        return {"input_ids": torch.Tensor([rows]), "attention_mask": torch.Tensor([[1] * 5])}

    def decode(self, outputs):
        if mode == "empty":
            return [None]
        ((_, ids),) = outputs
        value = ids.data[-1][1] / 1000
        samples = self.model_config.sampling_rate // 10
        if self.variant == "local":
            # Different channels show whether the worker mixes them.
            audio = torch.Tensor([[value] * samples, [0.0] * samples])
        else:
            audio = torch.Tensor([value] * samples)
        count = 2 if mode == "two_segments" else 1
        return [types.SimpleNamespace(audio_codes_list=[audio] * count)]


class AutoProcessor:
    @staticmethod
    def from_pretrained(path, *, trust_remote_code=False, **kwargs):
        assert trust_remote_code is True, "MOSS checkpoints define their own processor"
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        loads.append(("processor", {"path": path, **kwargs}))
        variant = _variant(path)
        codec_path = kwargs.pop("codec_path")
        assert _variant(codec_path) == ("codec-v2" if variant == "local" else "codec-v1")
        if variant == "local":
            assert kwargs.pop("codec_weight_dtype", "bf16") in ("bf16", "fp32")
            assert kwargs.pop("codec_attention_implementation", "sdpa") in (
                "sdpa", "flash_attention_2",
            )
            kwargs.pop("codec_compute_dtype", None)
        if variant == "voice-generator":
            kwargs.pop("normalize_inputs", None)
        if kwargs:
            # ProcessorMixin rejects anything the remote code did not take.
            raise TypeError(f"Unexpected keyword argument {next(iter(kwargs))}.")
        processors.append(Processor(variant, torch.Module()))
        return processors[-1]


class Model(torch.Module):
    def __init__(self, variant):
        super().__init__()
        self.options: list[dict] = []
        if variant == "local":
            self.transformer = torch.Module()
            self.generate = self._generate_local
        else:
            self.generate = self._generate_delay

    def _run(self, step, max_new_tokens, extra_rows):
        if mode == "oom":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        for _ in range(STEPS):
            step()
        count = max_new_tokens if mode == "truncated" else STEPS
        prompt = 1
        value = random.randint(1, 900)
        return [(prompt, torch.Tensor([[0, value]] * (prompt + extra_rows + count)))]

    def _generate_local(
        self, input_ids, attention_mask=None, max_new_tokens=None, max_new_frames=None,
        do_sample=True, text_temperature=1.0, text_top_p=1.0, text_top_k=50,
        audio_temperature=None, audio_top_p=None, audio_top_k=None,
        audio_repetition_penalty=None, temperature=1.0, top_p=0.95, top_k=50,
        repetition_penalty=1.0, use_kv_cache=True, n_vq_for_inference=None, nq=None, **kwargs,
    ):
        assert not kwargs, "upstream silently ignores unknown options"
        assert input_ids.device == attention_mask.device == self.device
        self.options.append({key: value for key, value in locals().items() if key != "self"})
        return self._run(self.transformer, max_new_tokens, 1)

    def _generate_delay(
        self, input_ids, attention_mask=None, max_new_tokens=1000, text_temperature=1.5,
        text_top_p=1.0, text_top_k=50, audio_temperature=1.7, audio_top_p=0.8, audio_top_k=25,
        audio_repetition_penalty=1.0,
    ):
        assert input_ids.device == attention_mask.device == self.device
        self.options.append({key: value for key, value in locals().items() if key != "self"})
        return self._run(self, max_new_tokens, 0)


class AutoModel:
    @staticmethod
    def from_pretrained(
        path, *, trust_remote_code=False, attn_implementation=None, torch_dtype=None
    ):
        assert trust_remote_code is True
        loads.append(("model", {
            "path": path, "attn_implementation": attn_implementation, "torch_dtype": torch_dtype,
        }))
        if mode == "load_oom":
            raise torch.OutOfMemoryError("CUDA out of memory while loading")
        # Loading consumes random numbers, which must not change a seeded result.
        random.random()
        models.append(Model(_variant(path)))
        return models[-1]
