"""Importable stand-ins for torch, Qwen, Whisper and nvidia-smi in batch stage processes.

A stage is a real child process, so its fakes have to be files on PYTHONPATH.
Every process books its card memory in a ledger file. The fake nvidia-smi adds up
the entries of living processes, as the driver does. Fake models never give memory
back while their process lives, which is the behavior the stages must survive.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_CARD = r'''
import json, os
from pathlib import Path

HOME = Path(os.environ["FAKE_GPU_DIR"])
held = 0


def log(event, **data):
    with (HOME / "calls.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, "pid": os.getpid(), **data}) + "\n")


def hold(mb, pid=None):
    global held
    held += mb
    (HOME / "ledger" / str(pid or os.getpid())).write_text(str(held))


def used():
    total = 0
    for entry in (HOME / "ledger").iterdir():
        try:
            os.kill(int(entry.name), 0)
        except ProcessLookupError:
            continue
        total += int(entry.read_text() or 0)
    return total


def load(name, mb, **details):
    log("load", model=name, card_before=used(), **details)
    hold(mb)
'''

_TORCH = r'''
import os
import fake_card

__version__ = "0-fake"
bfloat16, float32 = "bfloat16", "float32"


class version:
    cuda = "13.0"


class cuda:
    is_available = staticmethod(lambda: os.environ.get("FAKE_CUDA", "1") == "1")
    get_device_capability = staticmethod(lambda index: (7, 5))
    memory_allocated = max_memory_allocated = staticmethod(lambda: fake_card.held << 20)
    memory_reserved = max_memory_reserved = staticmethod(lambda: (fake_card.held + 100) << 20)
    empty_cache = staticmethod(lambda: None)


def manual_seed(seed):
    fake_card.log("seed", seed=seed)
'''

# Words in the text or description select a failure.
_QWEN = r'''
import os, sys, time
from pathlib import Path
import fake_card

_leak = []


class Qwen3TTSModel:
    @classmethod
    def from_pretrained(cls, checkpoint, **settings):
        fake_card.load(checkpoint, 7000, **settings)
        model = cls()
        _leak.append(model)
        return model

    def _act(self, text):
        fake_card.log("text", text=text)
        if "CRASH" in text:
            os._exit(9)
        if "HANG" in text:
            time.sleep(120)
        if "SLOW" in text:
            time.sleep(0.6)
        if "MEMORY" in text:
            raise RuntimeError("CUDA out of memory. private detail")
        if "BROKEN" in text:
            raise ValueError("private detail")
        if "STUCK" in text:
            fake_card.hold(300, pid=os.getppid())

    def generate_voice_design(self, *, text, language, instruct):
        self._act(instruct)
        return [[0.05, -0.05] * 1200], 24000

    def create_voice_clone_prompt(self, *, ref_audio, ref_text, x_vector_only_mode):
        assert Path(ref_audio).is_file() and ref_text and not x_vector_only_mode
        return ["prompt", ref_text]

    def generate_voice_clone(self, *, text, language, voice_clone_prompt):
        assert voice_clone_prompt[0] == "prompt"
        self._act(text)
        return [[0.1, -0.1] * 6000], 24000
'''

_WHISPER = r'''
import os, sys
from pathlib import Path
from types import SimpleNamespace
import fake_card


class WhisperModel:
    def __init__(self, checkpoint, **settings):
        fake_card.load(checkpoint, 900, torch="torch" in sys.modules, **settings)

    def transcribe(self, audio, **options):
        assert Path(audio).is_file()
        if os.environ.get("FAKE_ASR") == "library":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        if os.environ.get("FAKE_ASR") == "crash":
            os._exit(9)
        return iter([SimpleNamespace(text=" Heard. ", avg_logprob=-0.1)]), None
'''

_PIP = r'''
import sys
import fake_card

fake_card.log("pip", args=sys.argv[1:])
sys.exit(1)
'''

_SMI = """#!{python} -S
import os, sys
sys.path.insert(0, os.environ["FAKE_GPU_DIR"] + "/modules")
import fake_card
used = fake_card.used()
print(f"Fake T4, {{used}}, {{15360 - used}}")
"""


class FakeGpu:
    """Create the stand-ins below `home` and describe the environment that uses them."""

    def __init__(self, home: Path) -> None:
        self.home = home
        modules, binaries = home / "modules", home / "bin"
        for folder in (modules / "pip", binaries, home / "ledger"):
            folder.mkdir(parents=True)
        for name, body in {
            "fake_card.py": _CARD,
            "torch.py": _TORCH,
            "qwen_tts.py": _QWEN,
            "faster_whisper.py": _WHISPER,
            "ctranslate2.py": "",
            "soundfile.py": "",
            "pip/__init__.py": "",
            "pip/__main__.py": _PIP,
        }.items():
            (modules / name).write_text(body, encoding="utf-8")
        smi = binaries / "nvidia-smi"
        smi.write_text(_SMI.format(python=sys.executable), encoding="utf-8")
        smi.chmod(0o755)

    def env(self, **extra: str) -> dict[str, str]:
        return dict(
            os.environ,
            PYTHONPATH=str(self.home / "modules"),
            PATH=os.pathsep.join([str(self.home / "bin"), os.environ.get("PATH", "")]),
            FAKE_GPU_DIR=str(self.home),
            **extra,
        )

    def calls(self, event: str) -> list[dict[str, Any]]:
        path = self.home / "calls.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [call for call in map(json.loads, lines) if call["event"] == event]
