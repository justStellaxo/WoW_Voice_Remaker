"""Audio representation checks shared by the standalone and local TTS backends."""

from __future__ import annotations

import array
import tempfile
import unittest
from pathlib import Path

from wow_voice_remaker.audio.worker_wav import inspect_wav_file, to_pcm16, write_wav_atomic


class TestWorkerWav(unittest.TestCase):
    def test_pcm_units_apply_to_the_entire_buffer(self) -> None:
        for raw in ([1, 0, -1], [[1, 0, -1]], [[1], [0], [-1]], array.array("h", [1, 0, -1])):
            self.assertEqual(list(to_pcm16(raw)), [1, 0, -1])
        self.assertEqual(
            list(to_pcm16([1.01, 1, 0.5, 0, -1, -1.01])),
            [32767, 32767, 16384, 0, -32768, -32768],
        )

    def test_invalid_or_multichannel_audio_cannot_replace_a_clip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            meta = write_wav_atomic(path, [0.1, -0.1] * 40, 8000)
            self.assertEqual(meta, inspect_wav_file(path))
            self.assertEqual(meta[1:], (8000, 1, 10))
            for samples in ([], [[]], [[1, 2], [3, 4]], [float("nan")], [float("inf")]):
                with self.subTest(samples=samples), self.assertRaises(ValueError):
                    write_wav_atomic(path, samples, 8000)
                self.assertEqual(meta, inspect_wav_file(path))
            path.write_bytes(path.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                inspect_wav_file(path)
