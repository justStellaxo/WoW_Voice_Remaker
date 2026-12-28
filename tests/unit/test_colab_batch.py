"""Layer 1 unit tests for single-file remote GPU batch script generator & result.zip ingester."""

from __future__ import annotations

import ast
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import unittest
import wave
import weakref
import zipfile
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from tests.helpers import temp_workspace
from wow_voice_remaker.audio.mastering import decode_to_wav
from wow_voice_remaker.config import ProjectPaths
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    ArchiveSecurityError,
    AssignmentScope,
    CreationMethod,
    GameFlavor,
    JobState,
    ProfileStatus,
    ProjectConfig,
    QCStatus,
    SecurityError,
    sha256_file,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.queue import RenderQueueManager
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.assignment import AssignmentResolver
from wow_voice_remaker.voices.registry import VoiceRegistry
from wow_voice_remaker.workers.colab_batch import (
    BATCH_SCHEMA_VERSION,
    DEFAULT_MAX_SCRIPT_BYTES,
    BatchIngestError,
    BatchIntegrityError,
    BatchRenderItem,
    BatchRequest,
    BatchVoiceDesignItem,
    build_batch_request_from_queue,
    build_single_file_batch_script,
    ingest_batch_result_zip,
    parse_result_json_marker,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


class TestSingleFileBatchRunnerAndIngest(unittest.TestCase):
    def setUp(self) -> None:
        self._ws_ctx = temp_workspace(prefix="wvr_batch_")
        self.paths: ProjectPaths = self._ws_ctx.__enter__()
        self.db = ProjectDatabase(self.paths.db_path)
        self.db.connect()
        self.db.migrate()
        self.project_id = self.db.ensure_project(
            ProjectConfig(
                project_id="proj-batch",
                name="Remote Batch Test",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.paths.root,
        )
        self.store = ArtifactStore(self.paths.data_dir)
        self.registry = VoiceRegistry(self.db)
        self.resolver = AssignmentResolver(self.db)
        self.queue = RenderQueueManager(self.db, self.store)

        self.source_id = "src-batch"
        self.db.execute(
            """
            INSERT INTO corpus_source (
                id, project_id, adapter_id, source_name, upstream_revision,
                game_flavor, locale, import_sha256, license_notes,
                stats_json, imported_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.source_id,
                self.project_id,
                "voiceover_csv",
                "fictional_batch_fixture",
                "v1",
                GameFlavor.CLASSIC_ERA.value,
                "enUS",
                sha256_text("fictional-batch-fixture"),
                "Original fictional test fixture",
                "{}",
                utc_now_iso(),
            ),
        )

        self.profile = self.registry.create_profile(
            self.project_id,
            slug="osthaven_marshal",
            display_name="Osthaven Marshal",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original synthetic character voice.",
            design_instruction="Weathered highland marshal with calm baritone cadence.",
            status=ProfileStatus.APPROVED,
            reviewed_by="director",
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.NARRATOR,
            "narrator",
            self.profile["id"],
        )
        self.db.execute(
            """
            INSERT INTO npc (
                id, project_id, game_flavor, entity_type, entity_id, locale,
                name, race, sex, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "npc-marshal",
                self.project_id,
                GameFlavor.CLASSIC_ERA.value,
                "creature",
                4101,
                "enUS",
                "Marshal Thorne",
                "human",
                "male",
                self.source_id,
            ),
        )

        self.preset_id = "classic_voiceover_mp3_64k"
        self.preset_hash = sha256_text("classic_voiceover_mp3_64k:v1")

    def tearDown(self) -> None:
        self.db.close()
        self._ws_ctx.__exit__(None, None, None)

    def _add_utterance(self, utt_id: str, text: str) -> str:
        now = utc_now_iso()
        rev_id = f"rev-{utt_id}-1"
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO utterance (
                    id, project_id, game_flavor, locale, content_type,
                    source_identifier, npc_id, speaker_key, source_text,
                    source_text_sha256, raw_payload_json, source_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utt_id,
                    self.project_id,
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "accept",
                    f"quest:{utt_id}",
                    "npc-marshal",
                    "classic_era:creature:4101",
                    text,
                    sha256_text(text),
                    "{}",
                    self.source_id,
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, approval_status, created_at
                ) VALUES (?, ?, 1, ?, ?, 'v1', '{"style":"neutral","pace":1.0}', '[]',
                          'none', 'approved', ?)
                """,
                (rev_id, utt_id, text, sha256_text(text), now),
            )
        return rev_id

    def _run_standalone_script(
        self,
        script_path: Path,
        output_zip: Path,
        *extra_args: str,
    ) -> subprocess.CompletedProcess[str]:
        # Strip PYTHONPATH so we prove the generated script is 100% standalone.
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        return subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                str(script_path),
                "--dry-run-synthetic",
                "--output-zip",
                str(output_zip),
                "--heartbeat-interval",
                "0.2",
                *extra_args,
            ],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )

    def _render_fixture(
        self, count: int, *, real_engine: bool = False
    ) -> tuple[BatchRequest, Path]:
        for idx in range(count):
            self._add_utterance(f"u{idx}", f"Line number {idx} in the test batch.")
        engine = "qwen3-tts-1.7b" if real_engine else "synthetic"
        revision = "Qwen/Qwen3-TTS-12Hz-1.7B-Base" if real_engine else "synthetic-dry-run-v1"
        self.queue.build_queue(
            self.project_id,
            provider_id=engine,
            model_revision=revision,
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
        )
        request = build_batch_request_from_queue(
            self.db, self.project_id, request_id="fixture", engine_id=engine, audio_codec="wav"
        )
        self.assertEqual(len(request.items), count)
        script = self.paths.root / "fixture.py"
        archive = self.paths.root / "fixture.zip"
        build_single_file_batch_script(request, script)
        proc = self._run_standalone_script(script, archive)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return request, archive

    def _rewrite_result(self, archive: Path, change: Callable[[dict[str, Any]], None]) -> Path:
        output = self.paths.root / "changed.zip"
        with zipfile.ZipFile(archive) as source, zipfile.ZipFile(output, "w") as target:
            doc = json.loads(source.read("result.json"))
            change(doc)
            target.writestr("result.json", json.dumps(doc))
            for name in source.namelist():
                if name != "result.json":
                    target.writestr(name, source.read(name))
        return output

    def _ingest(self, archive: Path, **options: Any) -> Any:
        return ingest_batch_result_zip(
            archive, self.db, self.store, project_id=self.project_id, **options
        )

    def test_anchor_settings_reach_the_batch_but_local_recordings_never_do(self) -> None:
        self._add_utterance("one", "Stand back!")
        self._add_utterance("two", "Hello.")
        self.db.execute(
            "UPDATE utterance_revision SET delivery_plan_json=? WHERE utterance_id='one'",
            (json.dumps({"style": "urgent"}),),
        )
        self.registry.set_delivery_anchor(self.profile["id"], "urgent", style_params={
            "pace": 1.2, "energy": 0.9, "instruction": "Call out.", "private": "do not send",
        })
        self.registry.set_delivery_anchor(
            self.profile["id"], "neutral", reference_audio_sha256=sha256_text("local-only")
        )
        self.registry.approve_profile(self.profile["id"], "director")
        self.queue.build_queue(
            self.project_id, provider_id="synthetic", model_revision="synthetic-dry-run-v1",
            mastering_preset_id=self.preset_id, mastering_preset_hash=self.preset_hash,
        )
        request = build_batch_request_from_queue(
            self.db, self.project_id, request_id="fixture", engine_id="synthetic",
        )
        self.assertEqual(len(request.items), 1)
        self.assertEqual(request.items[0].delivery["instruction"], "Call out.")
        self.assertEqual(request.items[0].delivery["energy"], 0.9)
        self.assertNotIn("do not send", json.dumps(request.to_payload()))
        self.assertNotIn("Hello.", json.dumps(request.to_payload()))

    def test_batch_settings_match_local_checks(self) -> None:
        req, _ = self._render_fixture(1)
        for field in ("items", "voice_designs"):
            for invalid in (
                {"seed": True}, {"seed": 1.2}, {"seed": "1"}, {"seed": 2**64},
                {"locale": None}, {"archetype_hints": {"voice": False}},
            ):
                payload = req.to_payload()
                payload["input"][field][0].update(invalid)
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    BatchRequest.from_payload(payload)
        for invalid in (None, "calm", {"pace": -1}, {"tags": "angry"}):
            with self.subTest(delivery=invalid), self.assertRaises(ValueError):
                replace(req.items[0], delivery=invalid)
        for invalid in ('{"seed":true}', '{"seed":1,"seed":2}', '[]', '{"temp":1e999}'):
            self.db.execute("UPDATE render_job SET generation_params_json=?", (invalid,))
            with self.subTest(settings=invalid), self.assertRaises(ValueError):
                build_batch_request_from_queue(
                    self.db, self.project_id, request_id="selection", engine_id="synthetic"
                )

    def test_marker_and_archive_reject_ambiguous_documents(self) -> None:
        _, archive = self._render_fixture(1)
        for field in ('"version":2', '"metering":1e999'):
            with self.subTest(field=field), self.assertRaises(BatchIngestError):
                parse_result_json_marker('RESULT_JSON {' + field + ',"version":1}')
            changed = self.paths.root / "bad-document.zip"
            with zipfile.ZipFile(archive) as source, zipfile.ZipFile(changed, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name == "result.json":
                        data = data.replace(b"{", b"{" + field.encode() + b",", 1)
                    target.writestr(name, data)
            with self.subTest(field=field), self.assertRaisesRegex(BatchIngestError, "parse"):
                self._ingest(changed)
        self.assertEqual(len(self.queue.list_jobs(self.project_id, state=JobState.PENDING)), 1)

    def test_request_validation_and_selection(self) -> None:
        req, _ = self._render_fixture(2)
        for kwargs in (
            {"version": True},
            {"run_asr_check": "false"},
            {"items": req.items * 2},
            {"voice_designs": req.voice_designs * 2},
        ):
            with self.subTest(kwargs=list(kwargs)), self.assertRaises(ValueError):
                BatchRequest.from_payload(replace(req, **kwargs).to_payload())
        payload = req.to_payload()
        payload["input"]["run_asr_check"] = "false"
        with self.assertRaises(ValueError):
            BatchRequest.from_payload(payload)
        for invalid in ("../profile", "con", ".", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                replace(req.items[0], voice_profile_id=invalid)

        def export(limit: int | None = None, engine: str = "synthetic") -> BatchRequest:
            return build_batch_request_from_queue(
                self.db, self.project_id, request_id="selection", engine_id=engine, limit=limit
            )

        self.assertFalse(export(limit=0).items)
        with self.assertRaises(ValueError):
            export(limit=-1)
        self.assertFalse(export(engine="voxcpm2").items)
        self.db.execute(
            "UPDATE render_job SET model_revision = 'old' WHERE id = ?", (req.items[1].job_id,)
        )
        self.assertEqual(export().items, req.items[:1])
        self.db.execute("UPDATE utterance_revision SET approval_status = 'draft'")
        self.assertFalse(export().items)
        self.db.execute("UPDATE utterance_revision SET approval_status = 'approved'")
        self.db.execute("UPDATE voice_profile SET reference_audio_sha256 = 'local-only'")
        self.assertFalse(export().items)
        self.db.execute(
            "UPDATE voice_profile SET reference_audio_sha256 = NULL, status = 'retired'"
        )
        self.assertFalse(export().items)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for WAV roundtrip")
    def test_synthetic_run_never_completes_real_job(self) -> None:
        req, archive = self._render_fixture(1, real_engine=True)
        with self.assertRaises(BatchIntegrityError):
            self._ingest(archive, expected_request_id=req.request_id)
        self.assertEqual(self.queue.get_job(req.items[0].job_id)["state"], "pending")
        self.assertFalse(self.db.fetchall("SELECT * FROM artifact"))

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for WAV roundtrip")
    def test_bad_member_aborts_whole_batch_before_storing_any_masters(self) -> None:
        req, archive = self._render_fixture(2)
        changes = {
            "version": lambda d: d.update(version=True),
            "model": lambda d: d.update(model_revision="other"),
            "design": lambda d: d.update(task="voice_design_batch"),
            "missing key": lambda d: d["results"][1].pop("cache_key"),
            "wrong profile": lambda d: d["results"][1].update(voice_profile_id="other"),
            "wrong text": lambda d: d["results"][1].update(utterance_id="other"),
            "duration": lambda d: d["results"][1].update(duration_ms=3),
            "checksum": lambda d: d["results"][1].update(sha256="0" * 64),
            "duplicate": lambda d: d["results"].append(d["results"][1]),
            "conflict": lambda d: d.update(status="partial", errors=d["results"][:1]),
            "bad error": lambda d: d.update(
                status="partial", results=d["results"][:1], errors=[{"job_id": req.items[1].job_id}]
            ),
        }
        for label, change in changes.items():
            with self.subTest(label=label):
                with self.assertRaises(BatchIngestError):
                    self._ingest(self._rewrite_result(archive, change))
                self.assertEqual(len(self.queue.list_jobs(self.project_id, state="pending")), 2)
                self.assertFalse(self.db.fetchall("SELECT * FROM artifact"))
                self.assertFalse(list((self.paths.data_dir / "masters").rglob("*.wav")))
        with self.assertRaises(BatchIntegrityError):
            self._ingest(archive, expected_request=replace(req, items=req.items[:1]))

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for WAV roundtrip")
    def test_replay_and_jobs_claimed_during_decode_stay_untouched(self) -> None:
        req, archive = self._render_fixture(3)
        first, second, third = (item.job_id for item in req.items)

        def add_error(doc: dict[str, Any]) -> None:
            doc["status"] = "partial"
            doc["errors"] = [doc["results"].pop()]

        mixed = self._rewrite_result(archive, add_error)

        def claim_while_decoding(*args: Any, **kwargs: Any) -> Path:
            self.db.execute(
                "UPDATE render_job SET state='running', lease_owner='local' WHERE id IN (?, ?)",
                (first, third),
            )
            return decode_to_wav(*args, **kwargs)

        with patch("wow_voice_remaker.workers.colab_batch.decode_to_wav", claim_while_decoding):
            report = self._ingest(mixed)
        self.assertEqual(report.completed_job_ids, (second,))
        self.assertEqual(report.skipped_count, 2)
        self.assertEqual(report.failed_count, 0)
        self.assertEqual(self._ingest(mixed).skipped_count, 3)
        self.assertEqual(len(self.db.fetchall("SELECT * FROM artifact")), 1)
        for job_id in (first, third):
            self.assertEqual(self.queue.get_job(job_id)["lease_owner"], "local")
        self.db.execute(
            "UPDATE render_job SET state='pending', lease_owner=NULL WHERE state='running'"
        )
        self.registry.retire_profile(self.profile["id"])
        stopped = self.queue.list_jobs(self.project_id, state="cancelled")
        self.assertEqual({job["id"] for job in stopped}, {first, third})
        self.assertEqual(self._ingest(mixed).skipped_count, 3)
        self.assertEqual(self.queue.list_jobs(self.project_id, state="cancelled"), stopped)

    def test_incomplete_legacy_consent_prevents_batch_export_and_import(self) -> None:
        request, archive = self._render_fixture(1)
        self.db.execute("UPDATE voice_profile SET rights_status='withdrawn'")
        empty = build_batch_request_from_queue(
            self.db, self.project_id, request_id="later", engine_id="synthetic", audio_codec="wav"
        )
        self.assertFalse(empty.items)
        self.assertEqual(self._ingest(archive, expected_request=request).skipped_count, 1)
        self.assertFalse(self.db.fetchall("SELECT * FROM artifact"))
        self.assertEqual(len(self.queue.list_jobs(self.project_id, state="pending")), 1)

    def test_interactive_kernel_does_not_receive_a_successful_system_exit(self) -> None:
        _, archive = self._render_fixture(1)
        script = self.paths.root / "fixture.py"
        stream = io.StringIO()
        with (
            patch.object(sys, "argv", [str(script), "--output-zip", str(archive)]),
            redirect_stdout(stream),
        ):
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(parse_result_json_marker(stream.getvalue())["status"], "ok")

    def test_real_batch_requires_cuda_before_any_installation_or_model_access(self) -> None:
        self._render_fixture(1, real_engine=True)
        main = runpy.run_path(str(self.paths.root / "fixture.py"))["main"]
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.dict(main.__globals__, ensure_packages=lambda specs: self.fail("installed")),
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, "CUDA"),
        ):
            main(["--output-zip", str(self.paths.root / "no-gpu.zip")])

    def test_notebook_isolation_relays_heartbeats_and_returns_the_actual_archive(self) -> None:
        request, _ = self._render_fixture(2, real_engine=True)
        script = self.paths.root / "isolated.py"
        archive = self.paths.root / "isolated output.zip"
        generated = build_single_file_batch_script(request, script, isolate_python=True)
        self.assertEqual(generated.byte_size, script.stat().st_size)
        proc = self._run_standalone_script(script, archive, "--max-items", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"event":"heartbeat"', proc.stdout)
        summary = parse_result_json_marker(proc.stdout)
        self.assertEqual(summary["completed_count"], 1)
        self.assertTrue(summary["dry_run"])
        self.assertEqual(summary["zip_bytes"], archive.stat().st_size)
        with zipfile.ZipFile(archive) as result:
            payload = json.loads(result.read("result.json"))
        self.assertEqual(payload["request_id"], request.request_id)
        self.assertEqual(payload["results"][0]["job_id"], request.items[0].job_id)
        failure = self._run_standalone_script(script, archive, "--time-budget", "0")
        self.assertNotEqual(failure.returncode, 0)
        self.assertNotIn("RESULT_JSON", failure.stdout)

    def test_portable_whisper_accepts_pyav_19_without_metadata_errors(self) -> None:
        try:
            import av
        except ImportError:
            self.skipTest("PyAV is an optional ASR dependency")
        if int(av.__version__.partition(".")[0]) < 19:
            self.skipTest("This check covers PyAV 19 and newer")
        script = self.paths.root / "fixture.py"
        build_single_file_batch_script(BatchRequest(request_id="asr"), script)
        convert = runpy.run_path(str(script))["whisper_audio_input"]
        model = SimpleNamespace(feature_extractor=SimpleNamespace(sampling_rate=16000))
        path = self.paths.root / "input.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((2, 2, 24000, 0, "NONE", ""))
            stream.writeframes(b"\x00\x40\x00\x40" * 24000)
        pcm = convert(model, path)
        self.assertEqual(pcm.shape, (16000,))
        self.assertEqual(str(pcm.dtype), "float32")
        self.assertAlmostEqual(float(pcm.mean()), 0.5, places=4)

    def test_portable_asr_reports_the_failed_stage_without_discarding_other_clips(self) -> None:
        script = self.paths.root / "fixture.py"
        build_single_file_batch_script(BatchRequest(request_id="asr"), script)
        check = runpy.run_path(str(script))["run_optional_asr_check"]
        entries = [{"audio_rel_path": f"audio/{name}"} for name in ("bad", "failed", "ok")]

        def decode(model, path):
            if path.name == "bad":
                raise TypeError("private decoder detail")
            return path.name

        def transcribe(audio, **kwargs):
            if audio == "failed":
                raise RuntimeError("private inference detail")
            return [SimpleNamespace(text="Hello", avg_logprob=-0.2)], None

        def factory(*args, **kwargs):
            return SimpleNamespace(transcribe=transcribe)

        with (
            patch.dict(sys.modules, faster_whisper=SimpleNamespace(WhisperModel=factory)),
            patch.dict(check.__globals__, ensure_packages=lambda specs: None,
                       require_cuda=lambda: None, whisper_audio_input=decode),
        ):
            check(results=entries, audio_dir=self.paths.root / "audio", asr_model_id="small.en",
                  dry_run=False, heartbeat=SimpleNamespace(emit=lambda stage: None),
                  deadline=float("inf"))
        self.assertEqual(entries[0]["asr_check"]["stage"], "audio_decode")
        self.assertEqual(entries[1]["asr_check"]["stage"], "transcribe")
        self.assertEqual(entries[2]["asr_check"]["text"], "Hello")
        self.assertNotIn("private", json.dumps(entries))

    def test_qwen_uses_native_bfloat16_only_on_supported_cards(self) -> None:
        request, _ = self._render_fixture(1, real_engine=True)
        script = self.paths.root / "fixture.py"
        build_single_file_batch_script(request, script)
        pick = runpy.run_path(str(script))["qwen_cuda_dtype"]
        for major, minor, expected in [(7, 5, "fp32"), (8, 0, "bf16"), (8, 9, "bf16")]:
            cuda = SimpleNamespace(get_device_capability=lambda index, cap=(major, minor): cap)
            torch = SimpleNamespace(bfloat16="bf16", float32="fp32", cuda=cuda)
            self.assertEqual(pick(torch), expected)

    def test_real_qwen_batch_hands_off_to_asr_without_overlapping_models(self) -> None:
        request, archive = self._render_fixture(1, real_engine=True)
        script = self.paths.root / "fixture.py"
        build_single_file_batch_script(replace(request, run_asr_check=True), script)
        main = runpy.run_path(str(script))["main"]
        active = weakref.WeakSet()
        loads = []
        seeds = []
        spoken = request.items[0].text

        class FakeModel:
            def __init__(self, checkpoint, **settings):
                if active:
                    raise AssertionError("Previous model is still active")
                loads.append((checkpoint, settings))
                active.add(self)

            def generate_voice_design(self, **kwargs):
                return [[0.05, -0.05] * 1200], 24000

            def create_voice_clone_prompt(self, **kwargs):
                if not Path(kwargs["ref_audio"]).is_file() or not kwargs["ref_text"]:
                    raise AssertionError("Missing voice design")
                return ["synthetic-prompt"]

            def generate_voice_clone(self, **kwargs):
                if kwargs["voice_clone_prompt"] != ["synthetic-prompt"]:
                    raise AssertionError("Missing clone prompt")
                return [[0.1, -0.1] * 12000], 24000

            def transcribe(self, audio, **kwargs):
                if not Path(audio).is_file():
                    raise AssertionError("Missing clip for ASR")
                return [SimpleNamespace(text=spoken, avg_logprob=-0.1)], None

        modules = {
            "torch": SimpleNamespace(
                bfloat16="bfloat16",
                float32="float32",
                cuda=SimpleNamespace(
                    is_available=lambda: True, get_device_capability=lambda index: (7, 5)
                ),
                manual_seed=seeds.append,
            ),
            "qwen_tts": SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=FakeModel)),
            "faster_whisper": SimpleNamespace(WhisperModel=FakeModel),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(main.__globals__, ensure_packages=lambda specs: None,
                       query_nvidia_smi=lambda: ("test", 700, 12000)),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["--output-zip", str(archive)]), 0)
        self.assertFalse(active)
        self.assertEqual(seeds, [request.voice_designs[0].seed, request.items[0].seed])
        self.assertEqual([x[0] for x in loads], [
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            request.asr_model,
        ])
        self.assertEqual(loads[0][1]["device_map"], "cuda:0")
        self.assertEqual([x[1]["dtype"] for x in loads[:2]], ["float32", "float32"])
        self.assertEqual(loads[2][1]["device"], "cuda")
        with zipfile.ZipFile(archive) as result:
            payload = json.loads(result.read("result.json"))
        self.assertEqual(payload["results"][0]["asr_check"]["text"], spoken)
        self.assertEqual(payload["telemetry"]["vram_before_asr_mb"], 700)
        self.assertEqual(payload["telemetry"]["vram_after_cleanup_mb"], 700)
        self.assertFalse(payload["dry_run"])

    def test_time_and_item_limits_stop_before_synthesis(self) -> None:
        req, _ = self._render_fixture(1)
        script = self.paths.root / "fixture.py"
        work_dir = self.paths.root / "existing"
        work_dir.mkdir()
        original = work_dir / f"raw_{req.items[0].job_id}.wav"
        original.write_bytes(b"keep")
        output = self.paths.root / "budget.zip"
        for args in (("--time-budget", "1"), ("--max-items", "0"), ("--max-zip-bytes", "1024")):
            with self.subTest(args=args):
                proc = self._run_standalone_script(
                    script, output, "--work-dir", str(work_dir), *args
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                summary = parse_result_json_marker(proc.stdout)
                self.assertEqual(summary["status"], "partial")
                self.assertEqual(summary["completed_count"], 0)
                self.assertEqual(summary["zip_bytes"], output.stat().st_size)
                self.assertLessEqual(summary["zip_bytes"], 1024)
                self.assertTrue(proc.stdout.splitlines()[-1].startswith("RESULT_JSON "))
                self.assertEqual(original.read_bytes(), b"keep")
                self.assertEqual(list(work_dir.iterdir()), [original])
                with zipfile.ZipFile(output) as zf:
                    self.assertEqual(zf.namelist(), ["result.json"])
                self.assertEqual(
                    self._ingest(output, expected_request=req).pending_remaining_count, 1
                )
        build_single_file_batch_script(replace(req, max_zip_bytes=1024), script)
        proc = self._run_standalone_script(script, output, "--max-zip-bytes", "1000000")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLessEqual(output.stat().st_size, 1024)

    def test_final_zip_size_includes_asr_and_directory_overhead(self) -> None:
        script = self.paths.root / "packing.py"
        build_single_file_batch_script(BatchRequest(request_id="pack"), script)
        write_zip = runpy.run_path(str(script))["write_result_zip_atomic"]
        output = self.paths.root / "bounded.zip"
        sentinel = self.paths.root / "bounded.zip.tmp"
        sentinel.write_bytes(b"another job")
        clip = self.paths.root / "clip.flac"
        clip.write_bytes(b"fLaC" + bytes(range(256)) * 2)
        doc = {"status": "ok", "results": [], "errors": [], "telemetry": {}}
        files = []
        for i in range(2):
            name = f"audio/item-{i}.flac"
            doc["results"].append({"audio_rel_path": name, "asr_check": {"text": "a" * 2048}})
            files.append((name, clip))
        write_zip(output_zip=output, result_doc=doc, staged_files=files, max_zip_bytes=1150)
        self.assertLessEqual(output.stat().st_size, 1150)
        self.assertEqual(sentinel.read_bytes(), b"another job")
        with zipfile.ZipFile(output) as zf:
            saved = json.loads(zf.read("result.json"))
            self.assertEqual(saved["status"], "partial")
            self.assertEqual(saved["telemetry"]["completed_count"], 1)
            self.assertEqual(len(saved["results"]), 1)
            self.assertEqual(zf.namelist(), ["result.json", "audio/item-0.flac"])

    def test_script_generation_size_ast_and_size_cap_enforcement(self) -> None:
        req = BatchRequest(
            request_id="req-ast-001",
            task="tts_render_batch",
            engine_id="qwen3-tts-1.7b",
            voice_designs=(
                BatchVoiceDesignItem(
                    voice_profile_id="vp-marshal",
                    description="Weathered highland marshal with calm baritone cadence",
                    audition_text="Stand firm along the eastern ridge of Osthaven.",
                    locale="enUS",
                    seed=101,
                ),
            ),
            items=(
                BatchRenderItem(
                    job_id="rjob-001",
                    utterance_id="utt-001",
                    cache_key=sha256_text("cache-1"),
                    text="Lanterns flicker along the harbor wall before dusk.",
                    locale="enUS",
                    voice_profile_id="vp-marshal",
                    seed=1,
                ),
                BatchRenderItem(
                    job_id="rjob-002",
                    utterance_id="utt-002",
                    cache_key=sha256_text("cache-2"),
                    text="Bring word to the forge master at Kaelthar.",
                    locale="enUS",
                    voice_profile_id="vp-marshal",
                    seed=2,
                ),
            ),
        )
        script_path = self.paths.root / "batch_runner.py"
        gen = build_single_file_batch_script(req, script_path)

        self.assertTrue(script_path.is_file())
        self.assertLessEqual(gen.byte_size, DEFAULT_MAX_SCRIPT_BYTES)
        self.assertEqual(gen.sha256, sha256_file(script_path))
        self.assertEqual(gen.item_count, 2)
        self.assertEqual(gen.voice_design_count, 1)

        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        self.assertIsNotNone(tree)
        for lineno, line in enumerate(source.splitlines(), 1):
            self.assertLessEqual(
                len(line),
                100,
                f"Generated batch script line {lineno} exceeds 100 chars: {line!r}",
            )

        # Round-trip payload validation
        roundtrip = BatchRequest.from_payload(req.to_payload())
        self.assertEqual(roundtrip.request_id, req.request_id)
        self.assertEqual(len(roundtrip.items), 2)

        # Safety cap enforcement
        with self.assertRaises(ValueError):
            build_single_file_batch_script(
                req,
                self.paths.root / "too_small.py",
                max_script_bytes=10_000,
            )

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for lossless FLAC/WAV roundtrip")
    def test_end_to_end_dry_run_flac_heartbeats_and_ingest(self) -> None:
        self._add_utterance("utt-1", "Hold the northern bridge until the horn sounds.")
        self._add_utterance("utt-2", "Three crates of iron ore await inspection at Osthaven.")
        self._add_utterance("utt-3", "May clear winds guide your passage across the bay.")

        build_rep = self.queue.build_queue(
            self.project_id,
            provider_id="synthetic",
            model_revision="synthetic-dry-run-v1",
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 42},
        )
        self.assertEqual(build_rep.created, 3)

        batch_req = build_batch_request_from_queue(
            self.db,
            self.project_id,
            request_id="req-e2e-001",
            engine_id="synthetic",
            audio_codec="flac",
            run_asr_check=True,
        )
        self.assertEqual(len(batch_req.items), 3)
        self.assertEqual(len(batch_req.voice_designs), 1)

        script_path = self.paths.root / "run_e2e_batch.py"
        build_single_file_batch_script(batch_req, script_path)

        result_zip = self.paths.root / "out" / "result.zip"
        proc = self._run_standalone_script(script_path, result_zip)
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertTrue(result_zip.is_file())
        self.assertFalse((result_zip.parent / "result.zip.tmp").exists())

        # Inspect stdout JSONL heartbeats & RESULT_JSON marker
        heartbeats: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            if line.startswith("{"):
                ev = json.loads(line)
                if ev.get("event") == "heartbeat":
                    heartbeats.append(ev)
        self.assertGreaterEqual(len(heartbeats), 3)
        for heartbeat in heartbeats:
            self.assertEqual(heartbeat["request_id"], batch_req.request_id)
            self.assertEqual(heartbeat["project"], batch_req.project)
        stages = {hb["stage"] for hb in heartbeats}
        self.assertIn("bootstrap", stages)
        self.assertIn("packaging", stages)
        self.assertIn("done", stages)

        marker = parse_result_json_marker(proc.stdout)
        self.assertEqual(marker["version"], BATCH_SCHEMA_VERSION)
        self.assertEqual(marker["request_id"], "req-e2e-001")
        self.assertEqual(marker["status"], "ok")
        self.assertEqual(marker["completed_count"], 3)
        self.assertEqual(marker["failed_count"], 0)

        # Inspect ZIP entries & verify genuine FLAC magic header
        with zipfile.ZipFile(result_zip, "r") as zf:
            result_doc = json.loads(zf.read("result.json").decode("utf-8"))
            self.assertEqual(result_doc["status"], "ok")
            self.assertEqual(len(result_doc["results"]), 3)
            for item in result_doc["results"]:
                self.assertTrue(item["audio_rel_path"].endswith(".flac"))
                flac_bytes = zf.read(item["audio_rel_path"])
                self.assertTrue(flac_bytes.startswith(b"fLaC"))
                self.assertEqual(item["asr_check"], {"skipped_dry_run": True})

        # Ingest into real SQLite DB + ArtifactStore (real FFmpeg FLAC -> PCM WAV decode)
        report = ingest_batch_result_zip(
            result_zip,
            self.db,
            self.store,
            project_id=self.project_id,
            expected_request=batch_req,
        )
        self.assertEqual(report.status, "ok")
        self.assertEqual(report.ingested_count, 3)
        self.assertEqual(report.failed_count, 0)
        self.assertEqual(report.pending_remaining_count, 0)
        self.assertEqual(len(report.artifact_ids), 3)

        # Verify SQLite artifact rows & render_job transitions (NEVER auto-approves!)
        jobs = self.queue.list_jobs(self.project_id)
        self.assertEqual(len(jobs), 3)
        for job in jobs:
            self.assertEqual(job["state"], JobState.SUCCEEDED.value)
            self.assertIsNotNone(job["master_artifact_id"])
            art = self.db.fetchone(
                "SELECT * FROM artifact WHERE id = ?", (job["master_artifact_id"],)
            )
            assert art is not None
            self.assertEqual(art["kind"], "masters")
            self.assertEqual(art["format"], "wav")
            self.assertEqual(art["qc_status"], QCStatus.PENDING.value)
            self.assertEqual(art["approval_status"], ApprovalStatus.DRAFT.value)
            self.assertEqual(art["sample_rate_hz"], 24000)
            self.assertEqual(art["channels"], 1)
            self.assertGreater(int(art["duration_ms"]), 300)
            self.assertTrue(self.store.verify(str(art["rel_path"]), str(art["sha256"])))

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for partial resume test")
    def test_partial_result_resume_and_cache_deduplication(self) -> None:
        for idx in range(1, 5):
            self._add_utterance(f"utt-p{idx}", f"Patrol line number {idx} for Osthaven watch.")

        self.queue.build_queue(
            self.project_id,
            provider_id="synthetic",
            model_revision="synthetic-dry-run-v1",
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 7},
        )

        # Round 1: only 2 of 4 items finish (simulating time budget or zip cap partial save)
        req1 = build_batch_request_from_queue(
            self.db,
            self.project_id,
            request_id="req-partial-1",
            engine_id="synthetic",
        )
        self.assertEqual(len(req1.items), 4)
        script1 = self.paths.root / "partial_1.py"
        build_single_file_batch_script(req1, script1)

        zip1 = self.paths.root / "partial_1.zip"
        proc1 = self._run_standalone_script(script1, zip1, "--max-items", "2")
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        marker1 = parse_result_json_marker(proc1.stdout)
        self.assertEqual(marker1["status"], "partial")
        self.assertEqual(marker1["completed_count"], 2)

        rep1 = ingest_batch_result_zip(
            zip1,
            self.db,
            self.store,
            project_id=self.project_id,
            expected_request_id="req-partial-1",
        )
        self.assertEqual(rep1.status, "partial")
        self.assertEqual(rep1.ingested_count, 2)
        self.assertEqual(rep1.pending_remaining_count, 2)

        # Rebuilding the queue sees 2 cache hits and creates 0 duplicate jobs!
        rebuild = self.queue.build_queue(
            self.project_id,
            provider_id="synthetic",
            model_revision="synthetic-dry-run-v1",
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 7},
        )
        self.assertEqual(rebuild.cache_hits, 2)
        self.assertEqual(rebuild.created, 0)

        # Round 2: export ONLY remaining 2 pending jobs, execute, and ingest
        req2 = build_batch_request_from_queue(
            self.db,
            self.project_id,
            request_id="req-partial-2",
            engine_id="synthetic",
        )
        self.assertEqual(len(req2.items), 2)
        script2 = self.paths.root / "partial_2.py"
        build_single_file_batch_script(req2, script2)

        zip2 = self.paths.root / "partial_2.zip"
        proc2 = self._run_standalone_script(script2, zip2)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)

        rep2 = ingest_batch_result_zip(
            zip2,
            self.db,
            self.store,
            project_id=self.project_id,
            expected_request_id="req-partial-2",
        )
        self.assertEqual(rep2.status, "ok")
        self.assertEqual(rep2.ingested_count, 2)
        self.assertEqual(rep2.pending_remaining_count, 0)

        status = self.queue.status(self.project_id)
        self.assertEqual(status.counts_by_state[JobState.SUCCEEDED.value], 4)
        self.assertEqual(status.counts_by_state[JobState.PENDING.value], 0)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for error/negative tests")
    def test_item_errors_and_negative_security_checks(self) -> None:
        self._add_utterance("utt-s1", "First line succeeds cleanly.")
        self._add_utterance("utt-s2", "Second line encounters remote OOM.")
        self._add_utterance("utt-s3", "Third line remains untouched pending.")

        self.queue.build_queue(
            self.project_id,
            provider_id="synthetic",
            model_revision="synthetic-dry-run-v1",
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
        )
        jobs = self.queue.list_jobs(self.project_id)
        self.assertEqual(len(jobs), 3)

        # Generate a valid single-item FLAC zip first
        req = build_batch_request_from_queue(
            self.db,
            self.project_id,
            request_id="req-sec-1",
            engine_id="synthetic",
            limit=2,
        )
        script = self.paths.root / "sec_batch.py"
        build_single_file_batch_script(req, script)
        valid_zip = self.paths.root / "valid.zip"
        proc = self._run_standalone_script(script, valid_zip, "--max-items", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)

        # 1. Negative: mismatched request_id
        with self.assertRaises(BatchIngestError):
            ingest_batch_result_zip(
                valid_zip,
                self.db,
                self.store,
                project_id=self.project_id,
                expected_request_id="req-wrong-id",
            )
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["pending"], 3)

        # 2. Negative: tampered SHA-256 (flip 1 byte inside audio FLAC) -> zero DB mutations
        tampered_zip = self.paths.root / "tampered.zip"
        with zipfile.ZipFile(valid_zip, "r") as zin, zipfile.ZipFile(tampered_zip, "w") as zout:
            for info in zin.infolist():
                data = bytearray(zin.read(info.filename))
                if info.filename.startswith("audio/"):
                    data[-1] ^= 0xFF
                zout.writestr(info.filename, bytes(data))

        with self.assertRaises(BatchIntegrityError) as int_ctx:
            ingest_batch_result_zip(
                tampered_zip,
                self.db,
                self.store,
                project_id=self.project_id,
                expected_request_id="req-sec-1",
            )
        self.assertIsInstance(int_ctx.exception, SecurityError)
        self.assertEqual(self.queue.status(self.project_id).counts_by_state["pending"], 3)

        # 3. Negative: path-traversal ZIP rejected by extract_zip_safely
        traversal_zip = self.paths.root / "traversal.zip"
        with zipfile.ZipFile(traversal_zip, "w") as zf:
            zf.writestr("../escape.txt", b"malicious")
            zf.writestr("result.json", b"{}")
        with self.assertRaises(ArchiveSecurityError):
            ingest_batch_result_zip(
                traversal_zip,
                self.db,
                self.store,
                project_id=self.project_id,
            )

        # 4. Valid zip with 1 succeeded item + 1 recorded error + 1 untouched pending item
        mixed_zip = self.paths.root / "mixed.zip"
        with zipfile.ZipFile(valid_zip, "r") as zin, zipfile.ZipFile(mixed_zip, "w") as zout:
            doc = json.loads(zin.read("result.json").decode("utf-8"))
            doc["status"] = "partial"
            doc["errors"] = [
                {
                    "job_id": jobs[1]["id"],
                    "cache_key": jobs[1]["cache_key"],
                    "code": "E_CUDA_OOM",
                    "message": "Simulated remote OOM",
                    "retryable": True,
                }
            ]
            doc["telemetry"]["failed_count"] = 1
            zout.writestr("result.json", json.dumps(doc).encode("utf-8"))
            for info in zin.infolist():
                if info.filename != "result.json":
                    zout.writestr(info.filename, zin.read(info.filename))

        mixed_report = ingest_batch_result_zip(
            mixed_zip,
            self.db,
            self.store,
            project_id=self.project_id,
            expected_request=req,
        )
        self.assertEqual(mixed_report.ingested_count, 1)
        self.assertEqual(mixed_report.failed_count, 1)
        self.assertEqual(mixed_report.pending_remaining_count, 1)

        j0 = self.queue.get_job(jobs[0]["id"])
        j1 = self.queue.get_job(jobs[1]["id"])
        j2 = self.queue.get_job(jobs[2]["id"])
        assert j0 and j1 and j2
        self.assertEqual(j0["state"], JobState.SUCCEEDED.value)
        self.assertEqual(j1["state"], JobState.FAILED.value)
        self.assertEqual(j1["error_code"], "E_CUDA_OOM")
        self.assertEqual(j2["state"], JobState.PENDING.value)

    @unittest.skipUnless(HAS_FFMPEG, "FFmpeg/ffprobe required for zip cap & voice design tests")
    def test_voice_design_batch_and_zip_size_cap_cutoff(self) -> None:
        req = BatchRequest(
            request_id="req-vd-01",
            task="voice_design_batch",
            engine_id="voxcpm2",
            voice_designs=(
                BatchVoiceDesignItem(
                    voice_profile_id="vp-elder-1",
                    description="Gravelly aged sage with warm cadence",
                    audition_text="Listen closely to the whisper of the pines.",
                ),
                BatchVoiceDesignItem(
                    voice_profile_id="vp-scout-2",
                    description="Brisk youthful ranger with bright clarity",
                    audition_text="Tracks lead north across the frozen brook.",
                ),
            ),
            max_zip_bytes=48_000,  # Tight cap triggers partial cutoff cleanly
        )
        script = self.paths.root / "vd_batch.py"
        build_single_file_batch_script(req, script)
        out_zip = self.paths.root / "vd_result.zip"

        proc = self._run_standalone_script(script, out_zip)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        marker = parse_result_json_marker(proc.stdout)
        self.assertEqual(marker["request_id"], "req-vd-01")
        self.assertIn(marker["status"], ("ok", "partial"))
        self.assertLessEqual(out_zip.stat().st_size, req.max_zip_bytes)


if __name__ == "__main__":
    unittest.main()
