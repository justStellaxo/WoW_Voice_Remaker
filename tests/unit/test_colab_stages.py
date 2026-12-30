"""Stage processes of the single-file batch runner, checked with fake models and a fake card."""

from __future__ import annotations

import contextlib
import io
import json
import os
import runpy
import signal
import subprocess
import sys
import time
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from tests.gpu_runner_fakes import FakeGpu
from tests.unit.test_colab_batch import HAS_FFMPEG, BatchFixture
from wow_voice_remaker.workers.colab_batch import (
    BatchRenderItem,
    BatchRequest,
    BatchVoiceDesignItem,
    build_single_file_batch_script,
    parse_result_json_marker,
)


def _request(*texts: str, voices: tuple[str, ...] = ("Calm.",), **options: Any) -> BatchRequest:
    """One line per text, spoken by the given voices in turn."""
    return BatchRequest(
        request_id="stages",
        items=tuple(
            BatchRenderItem(
                f"job{i}", f"line{i}", f"key{i}", text, voice_profile_id=f"v{i % len(voices)}",
                seed=i + 1,
            )
            for i, text in enumerate(texts)
        ),
        voice_designs=tuple(
            BatchVoiceDesignItem(f"v{i}", voice, "A short test.", seed=70 + i)
            for i, voice in enumerate(voices)
        ),
        **{"audio_codec": "wav", "asr_model": "small.en", **options},
    )


@unittest.skipIf(os.name == "nt", "The fake card relies on POSIX process checks")
class TestBatchStages(BatchFixture):
    def setUp(self) -> None:
        super().setUp()
        self.gpu = FakeGpu(self.paths.root / "gpu")
        self.script = self.paths.root / "stages.py"
        self.archive = self.paths.root / "stages.zip"

    def _run(
        self, request: BatchRequest, *args: str, limits: dict[str, float] | None = None, **env: str
    ) -> dict[str, Any]:
        """Run the parent in this process. Its stages are real child processes."""
        build_single_file_batch_script(request, self.script)
        main = runpy.run_path(str(self.script))["main"]
        self.output = io.StringIO()
        with (
            patch.dict(os.environ, self.gpu.env(**env)),
            patch.dict(main.__globals__, limits or {}),
            contextlib.redirect_stdout(self.output),
        ):
            self.exit_code = main(["--output-zip", str(self.archive), *args])
        with zipfile.ZipFile(self.archive) as result:
            doc = json.loads(result.read("result.json"))
            self.assertEqual(
                set(result.namelist()),
                {"result.json", *(entry["audio_rel_path"] for entry in doc["results"])},
            )
        self.assertNotIn("private", json.dumps(doc))
        return doc

    def _run_out_of_time(
        self, request: BatchRequest, budget: int, **options: Any
    ) -> tuple[dict[str, Any], int]:
        """Run with a short budget. A busy computer needs a longer one to finish any clip."""
        doc: dict[str, Any] = {}
        for seconds in (budget, budget * 5, budget * 15):
            self.gpu = FakeGpu(self.paths.root / f"gpu-{seconds}")  # Its calls start at zero
            doc = self._run(request, "--time-budget", str(seconds), **options)
            if doc["results"]:
                return doc, seconds
        return doc, budget

    def _stages(self, doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
        return {stage["stage"]: stage for stage in doc["telemetry"]["stages"]}

    def test_each_model_starts_on_an_empty_card_although_nothing_frees_memory(self) -> None:
        doc = self._run(_request("One.", "Two.", run_asr_check=True))
        self.assertEqual((self.exit_code, doc["status"], doc["dry_run"]), (0, "ok", False))
        loads = self.gpu.calls("load")
        self.assertEqual([call["model"] for call in loads], [
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "small.en",
        ])
        self.assertEqual([call["card_before"] for call in loads], [0, 0, 0])
        self.assertEqual(len({call["pid"] for call in loads} - {os.getpid()}), 3)
        self.assertEqual([call.get("dtype") for call in loads], ["float32", "float32", None])
        self.assertEqual([call["seed"] for call in self.gpu.calls("seed")], [70, 1, 2])
        # CTranslate2 must not meet the CUDA libraries of PyTorch.
        self.assertFalse(loads[2]["torch"])
        self.assertEqual(doc["results"][1]["asr_check"]["text"], "Heard.")

        stages = self._stages(doc)
        self.assertEqual(list(stages), ["setup", "voice_design", "synthesis", "asr"])
        self.assertEqual(stages["synthesis"]["gpu_used_mb"], {
            "before": 0, "loaded": 7000, "peak": 7000, "after_cleanup": 7000, "after_exit": 0,
        })
        self.assertEqual(stages["synthesis"]["torch_mb"], {
            "loaded_allocated": 7000, "peak_allocated": 7000, "peak_reserved": 7100,
            "after_cleanup_allocated": 7000, "after_cleanup_reserved": 7100,
        })
        self.assertEqual(stages["asr"]["gpu_used_mb"]["peak"], 900)
        self.assertIsNone(stages["asr"]["torch_mb"]["peak_allocated"])
        telemetry = doc["telemetry"]
        self.assertTrue(telemetry["gpu_released_between_stages"])
        self.assertEqual(telemetry["runtime"], {"torch": "0-fake", "cuda": "13.0"})
        self.assertEqual(telemetry["vram_before_asr_mb"], 0)
        self.assertEqual(telemetry["vram_peak_mb"], 7000)
        self.assertEqual(telemetry["vram_after_cleanup_mb"], 0)
        self.assertIn('{"event":"stage_end","stage":"voice_design"', self.output.getvalue())

    def test_memory_that_stays_after_a_process_exit_is_reported(self) -> None:
        doc = self._run(_request("STUCK."), limits={"RELEASE_WAIT_S": 0.0})
        stages = self._stages(doc)
        self.assertTrue(stages["voice_design"]["gpu_released"])
        self.assertFalse(stages["synthesis"]["gpu_released"])
        self.assertEqual(stages["synthesis"]["gpu_used_mb"]["after_exit"], 7300)
        self.assertFalse(doc["telemetry"]["gpu_released_between_stages"])

    def test_without_nvidia_smi_the_release_stays_unknown(self) -> None:
        (self.gpu.home / "bin" / "nvidia-smi").unlink()
        with patch.dict(os.environ, {"PATH": str(self.gpu.home / "bin")}):
            doc = self._run(_request("One."))
        self.assertEqual(doc["status"], "ok")
        self.assertIsNone(doc["telemetry"]["gpu_released_between_stages"])
        stage = self._stages(doc)["synthesis"]
        self.assertEqual(set(stage["gpu_used_mb"].values()), {None})
        self.assertEqual(stage["torch_mb"]["peak_allocated"], 7000)

    def test_crashed_synthesis_keeps_finished_clips_and_still_transcribes(self) -> None:
        doc = self._run(_request("One.", "CRASH.", "Three.", run_asr_check=True))
        self.assertEqual((self.exit_code, doc["status"]), (0, "partial"))
        self.assertEqual([entry["job_id"] for entry in doc["results"]], ["job0"])
        self.assertEqual(doc["errors"], [])
        self.assertEqual(doc["results"][0]["asr_check"]["text"], "Heard.")
        stage = self._stages(doc)["synthesis"]
        self.assertEqual((stage["status"], stage["code"]), ("failed", "E_WORKER_CRASHED"))
        self.assertEqual(stage["exit_code"], 9)
        self.assertTrue(stage["gpu_released"])

    def test_item_failures_are_typed_and_do_not_stop_the_stage(self) -> None:
        doc = self._run(_request("BROKEN.", "MEMORY.", "Three."))
        self.assertEqual(doc["status"], "partial")
        self.assertEqual([entry["job_id"] for entry in doc["results"]], ["job2"])
        self.assertEqual(
            [(e["job_id"], e["code"], e["retryable"]) for e in doc["errors"]],
            [("job0", "E_SYNTHESIS_FAILED", False), ("job1", "E_CUDA_OOM", True)],
        )
        self.assertEqual(self._stages(doc)["synthesis"]["status"], "ok")
        self.assertIn("synthesis failed for job0: ValueError: private", self.output.getvalue())

    def test_lines_never_use_another_voice_after_a_design_failure(self) -> None:
        doc = self._run(_request("One.", "Two.", "Three.", voices=("Calm.", "BROKEN.")))
        self.assertEqual([entry["job_id"] for entry in doc["results"]], ["job0", "job2"])
        self.assertEqual([error["job_id"] for error in doc["errors"]], ["job1"])

        doc = self._run(_request("One.", "Two.", voices=("Calm.", "CRASH.")))
        self.assertEqual([entry["job_id"] for entry in doc["results"]], ["job0"])
        self.assertEqual((doc["status"], doc["errors"]), ("partial", []))

    def test_no_usable_voice_skips_the_second_model(self) -> None:
        doc = self._run(_request("One.", voices=("CRASH.",)))
        self.assertEqual((self.exit_code, doc["status"]), (1, "error"))
        self.assertEqual((doc["results"], doc["errors"]), ([], []))
        self.assertEqual(list(self._stages(doc)), ["setup", "voice_design"])

    def test_hanging_stage_is_stopped_with_its_finished_clips(self) -> None:
        request = _request("One.", "HANG.", save_margin_s=0, run_asr_check=True)
        doc, budget = self._run_out_of_time(request, 6, limits={"MIN_GRACE_S": 0.3})
        self.assertEqual((self.exit_code, doc["status"]), (0, "partial"))
        self.assertEqual([entry["job_id"] for entry in doc["results"]], ["job0"])
        stage = self._stages(doc)["synthesis"]
        self.assertEqual((stage["status"], stage["code"]), ("timeout", "E_TIMEOUT"))
        self.assertTrue(stage["gpu_released"])
        self.assertLess(doc["telemetry"]["duration_s"], budget + 14)

    def test_soft_deadline_finishes_the_current_clip_and_leaves_the_rest_pending(self) -> None:
        request = _request(*["SLOW."] * 300, save_margin_s=0)
        doc, _ = self._run_out_of_time(request, 4)
        self.assertEqual((doc["status"], doc["errors"]), ("partial", []))
        self.assertLess(0, len(doc["results"]))
        self.assertLess(len(doc["results"]), 300)
        self.assertEqual(len(self.gpu.calls("text")), len(doc["results"]) + 1)
        stage = self._stages(doc)["synthesis"]
        self.assertEqual((stage["status"], stage["exit_code"]), ("partial", 0))

    def test_transcription_failures_leave_the_audio_untouched(self) -> None:
        for mode, stage_name, code in (
            ("library", "cuda_library", "E_STAGE_FAILED"),
            ("crash", "asr_process", "E_WORKER_CRASHED"),
        ):
            with self.subTest(mode=mode):
                doc = self._run(_request("One.", run_asr_check=True), FAKE_ASR=mode)
                self.assertEqual(doc["status"], "ok")
                self.assertEqual(
                    doc["results"][0]["asr_check"], {"error": "E_ASR_FAILED", "stage": stage_name}
                )
                self.assertEqual(self._stages(doc)["asr"]["code"], code)

    def test_cuda_is_required_before_any_installation_or_model_access(self) -> None:
        (self.gpu.home / "modules" / "qwen_tts.py").unlink()
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            self._run(_request("One."), FAKE_CUDA="0")
        self.assertFalse(self.gpu.calls("pip") or self.gpu.calls("load"))
        with self.assertRaisesRegex(RuntimeError, "setup failed"):
            self._run(_request("One."))
        self.assertIn("qwen-tts==0.1.1", self.gpu.calls("pip")[0]["args"])
        self.assertFalse(self.archive.exists())

    def test_stage_ends_with_its_parent(self) -> None:
        build_single_file_batch_script(_request("HANG."), self.script, isolate_python=True)
        with subprocess.Popen(
            [sys.executable, str(self.script), "--output-zip", str(self.archive)],
            # The killed parent cannot remove its folder. This one goes with the fixture.
            env={**self.gpu.env(), "TMPDIR": str(self.paths.root)},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) as launcher:
            try:
                give_up = time.monotonic() + 30
                while not (texts := self.gpu.calls("text")[1:]) and time.monotonic() < give_up:
                    time.sleep(0.05)
                stage_pid = texts[0]["pid"]
            finally:
                launcher.send_signal(signal.SIGINT)
        give_up = time.monotonic() + 10
        while time.monotonic() < give_up:
            try:
                os.kill(stage_pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        os.kill(stage_pid, signal.SIGKILL)
        self.fail("The stage process kept the card after its parent was killed")

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for ingestion")
    def test_stage_telemetry_reaches_the_ingest_report(self) -> None:
        request, _ = self._render_fixture(3, real_engine=True)
        items = (request.items[0], replace(request.items[1], text="CRASH."), request.items[2])
        doc = self._run(replace(request, items=items, run_asr_check=True))
        report = self._ingest(self.archive, expected_request=request)
        self.assertEqual(report.completed_job_ids, (items[0].job_id,))
        self.assertEqual((report.failed_count, report.pending_remaining_count), (0, 2))
        self.assertEqual(report.to_dict()["telemetry"], doc["telemetry"])
        self.assertTrue(report.telemetry["gpu_released_between_stages"])

        def older_runner(result: dict[str, Any]) -> None:
            for key in ("stages", "runtime", "gpu_released_between_stages"):
                del result["telemetry"][key]

        self.db.execute("UPDATE render_job SET state='pending', master_artifact_id=NULL")
        old = self._ingest(self._rewrite_result(self.archive, older_runner))
        self.assertEqual(old.ingested_count, 1)
        self.assertNotIn("stages", old.telemetry)

    def test_source_without_a_file_can_start_its_stages(self) -> None:
        build_single_file_batch_script(_request("One."), self.script)
        source = self.script.read_text(encoding="utf-8")
        self.script.unlink()
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["job.py", "--dry-run-synthetic", "--output-zip",
                                       str(self.archive)]),
            contextlib.redirect_stdout(output),
        ):
            exec(compile(source, "job.py", "exec"),
                 {"__name__": "__main__", "__file__": "/missing/job.py"})
        self.assertEqual(parse_result_json_marker(output.getvalue())["status"], "ok")


class TestPortableTranscription(BatchFixture):
    def setUp(self) -> None:
        super().setUp()
        script = self.paths.root / "asr.py"
        build_single_file_batch_script(BatchRequest(request_id="asr"), script)
        self.runner = runpy.run_path(str(script))

    def test_a_failed_clip_does_not_discard_the_others(self) -> None:
        transcribe_clips = self.runner["transcribe_clips"]
        clips = [{"job_id": n, "audio_rel_path": f"audio/{n}"} for n in ("bad", "failed", "ok")]
        checks: dict[str, Any] = {}

        def decode(model: Any, path: Path) -> str:
            if path.name == "bad":
                raise TypeError("private decoder detail")
            return path.name

        def transcribe(audio: str, **kwargs: Any) -> Any:
            self.assertIs(kwargs["vad_filter"], False)
            if audio == "failed":
                raise RuntimeError("private inference detail")
            return [SimpleNamespace(text="Hello", avg_logprob=-0.2)], None

        whisper = SimpleNamespace(
            WhisperModel=lambda *args, **kwargs: SimpleNamespace(transcribe=transcribe)
        )
        with (
            patch.dict(sys.modules, faster_whisper=whisper),
            patch.dict(
                transcribe_clips.__globals__, ensure_packages=lambda specs: None,
                needs_cublas_12=lambda: False, whisper_audio_input=decode,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for deadline in (float("inf"), 0.0):
                transcribe_clips(
                    clips, work_dir=self.paths.root, model_id="small.en", deadline=deadline,
                    record=lambda job, check: checks.setdefault(job, []).append(check),
                    loaded=lambda: None,
                )
        self.assertEqual([checks[n][0].get("stage") for n in ("bad", "failed", "ok")],
                         ["audio_decode", "transcribe", None])
        self.assertEqual(checks["ok"][0]["text"], "Hello")
        self.assertEqual(checks["ok"][1], {"skipped_budget": True})
        self.assertNotIn("private", json.dumps(checks))

    def test_cublas_12_is_added_only_for_a_build_that_opens_it(self) -> None:
        provide, needs = self.runner["provide_cublas_12"], self.runner["needs_cublas_12"]
        site = self.paths.root / "site"
        (site / "ctranslate2").mkdir(parents=True)
        (site / "ctranslate2.libs").mkdir()
        library = site / "ctranslate2.libs" / "libctranslate2-1.so.4"
        origin = SimpleNamespace(origin=str(site / "ctranslate2" / "__init__.py"))
        for content, expected in ((b"\0libcublas.so.12\0", True), (b"\0libcublas.so.13\0", False)):
            library.write_bytes(content)
            with patch("importlib.util.find_spec", return_value=origin):
                self.assertEqual(needs(), expected)

        for present in (True, False):
            loaded: list[str] = []
            installs: list[list[str]] = []

            def load(name: str, present: bool = present, loaded: list[str] = loaded) -> None:
                if name == "libcublas.so.12" and not present:
                    raise OSError(name)
                loaded.append(Path(name).name)

            with (
                patch("ctypes.CDLL", load),
                patch("subprocess.run", lambda cmd, installs=installs, **kw: installs.append(cmd)),
            ):
                provide(self.paths.root / "cublas")
            if present:
                self.assertEqual((loaded, installs), (["libcublas.so.12"], []))
            else:
                self.assertIn("nvidia-cublas-cu12==12.9.3.13", installs[0])
                self.assertEqual(
                    loaded, ["libnvrtc.so.12", "libcublasLt.so.12", "libcublas.so.12"]
                )


if __name__ == "__main__":
    unittest.main()
