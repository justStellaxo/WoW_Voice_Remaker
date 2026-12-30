"""Layer 5 negative export validator tests covering all 9 required failure codes."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

from tests.helpers import fixture_path
from wow_voice_remaker.domain import sha256_file
from wow_voice_remaker.export import (
    VAL_AUDIO_DECODE_FAILED,
    VAL_AUDIO_FORMAT_MISMATCH,
    VAL_CASE_PATH_COLLISION,
    VAL_DUPLICATE_LOOKUP_KEY,
    VAL_IMPLAUSIBLE_DURATION,
    VAL_MANIFEST_MISMATCH,
    VAL_MISSING_AUDIO_FILE,
    VAL_MISSING_DISCLOSURE,
    VAL_MISSING_REQUIRED_FILE,
    VAL_PATH_ESCAPE,
    VAL_PLAYER_CONTRACT,
    VAL_SIZE_LIMIT_EXCEEDED,
    StagingValidator,
)
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.services import StudioService


class TestExportValidatorNegative(unittest.TestCase):
    _base_tmp: tempfile.TemporaryDirectory[str]
    _golden_staging: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._base_tmp = tempfile.TemporaryDirectory(prefix="wvr_val_neg_base_")
        base = Path(cls._base_tmp.name)

        src = fixture_path("vertical_slice", "voiceover_sample.csv")
        lines = src.read_text(encoding="utf-8").splitlines()
        mini_csv = base / "mini_3.csv"
        mini_csv.write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")

        with StudioService.init_project(
            base / "proj",
            name="Validator Negative Fixture",
            game_flavor="classic_era",
            locale="enUS",
        ) as svc:
            svc.apply_corpus(
                "voiceover_csv",
                mini_csv,
                source_name="mini_3",
                upstream_revision="v1",
                license_notes="100% original synthetic test fixture",
            )
            svc.prepare_text(auto_approve_deterministic=True, reviewed_by="val-tester")
            svc.seed_archetypes(auto_approve=True, reviewed_by="val-tester")
            svc.assign_voices()
            svc.build_render_queue(only_approved_revisions=True)
            svc.run_render_queue(tts_provider=SyntheticTTSProvider())
            svc.master_succeeded_jobs()
            svc.run_qc(asr_provider=MockASRProvider())
            svc.approve_passing_artifacts("val-tester")
            exp = svc.build_export(adapter_id="classic_era_voiceover")
            cls._golden_staging = Path(exp["staging_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._base_tmp.cleanup()

    def _clone_staging(self, work_dir: Path) -> Path:
        dst = work_dir / self._golden_staging.name
        shutil.copytree(self._golden_staging, dst)
        return dst

    def _refresh_inventory(self, root: Path, rel: str) -> None:
        manifest_path = root / "generated/manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = data["files"][rel]
        row["byte_size"] = (root / rel).stat().st_size
        row["sha256"] = sha256_file(root / rel)
        manifest_path.write_text(json.dumps(data), encoding="utf-8")

    def test_player_registration_cannot_be_broken_even_with_matching_hashes(self) -> None:
        toc = "AI_VoiceOverData_Classic.toc"
        lookup = "generated/lookup-data.lua"
        lengths = "generated/sound-length-data.lua"
        for rel, old, new in (
            (toc, "DataModule-Version: 1", "DataModule-Version: 2"),
            (toc, "generated/sound-length-data.lua\nModule.lua",
             "Module.lua\ngenerated/sound-length-data.lua"),
            ("Module.lua", "DataModules:Register", "DataModules:Skip"),
            (lookup, "_Lookup =", "_Wrong ="),
            (lookup, '["player"]', '["other"]'),
            (lookup, '["quest_id"] = 9101', '["quest_id"] = 0'),
            (lengths, "_SoundLengths =", "_Wrong ="),
        ):
            with self.subTest(file=rel, value=old), tempfile.TemporaryDirectory() as td:
                root = self._clone_staging(Path(td))
                file = root / rel
                original = file.read_text(encoding="utf-8")
                self.assertIn(old, original)
                file.write_text(original.replace(old, new, 1), encoding="utf-8")
                self._refresh_inventory(root, rel)
                report = StagingValidator().validate(root)
                self.assertIn(VAL_PLAYER_CONTRACT, report.error_codes)

    def test_a_plausible_but_wrong_playback_duration_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = self._clone_staging(Path(td))
            rel = "generated/sound-length-data.lua"
            lines = (root / rel).read_text(encoding="utf-8").splitlines()
            lines = [
                line.partition("=")[0] + "= 21.123," if "q9101_accept_" in line else line
                for line in lines
            ]
            (root / rel).write_text("\n".join(lines) + "\n", encoding="utf-8")
            self._refresh_inventory(root, rel)
            self.assertIn(VAL_IMPLAUSIBLE_DURATION, StagingValidator().validate(root).error_codes)

    def test_decodable_pcm_instead_of_mp3_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = self._clone_staging(Path(td))
            path = next(root.rglob("*.mp3"))
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 44100, 0, "NONE", ""))
                out.writeframes(b"\0\0" * 44100)
            self._refresh_inventory(root, path.relative_to(root).as_posix())
            report = StagingValidator().validate(root)
            self.assertIn(VAL_AUDIO_FORMAT_MISMATCH, report.error_codes)

    def test_baseline_staging_passes(self) -> None:
        report = StagingValidator().validate(self._golden_staging)
        self.assertTrue(report.passed, msg=report.to_dict())
        self.assertEqual(report.error_codes, ())
        self.assertEqual(report.checked_audio_files, 3)

    def test_01_val_missing_required_file(self) -> None:
        for rel in (
            "AI_VoiceOverData_Classic.toc",
            "Module.lua",
            "generated/lookup-data.lua",
            "generated/sound-length-data.lua",
            "generated/manifest.json",
        ):
            with self.subTest(missing=rel), tempfile.TemporaryDirectory() as td:
                staged = self._clone_staging(Path(td))
                (staged / rel).unlink()
                report = StagingValidator().validate(staged)
                self.assertFalse(report.passed)
                self.assertIn(VAL_MISSING_REQUIRED_FILE, report.error_codes)

    def test_02_val_missing_audio_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            mp3s = sorted((staged / "generated/sounds/quests").glob("*.mp3"))
            self.assertTrue(mp3s)
            mp3s[0].unlink()

            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_MISSING_AUDIO_FILE, report.error_codes)

    def test_03_val_duplicate_lookup_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            lookup_path = staged / "generated/lookup-data.lua"
            content = lookup_path.read_text(encoding="utf-8")
            marker = '["9101:accept:creature:1001"] = {'
            self.assertIn(marker, content)
            dup_entry = (
                '    ["9101:accept:creature:1001"] = {\n'
                '      ["content_type"] = "accept",\n'
                '      ["entity_id"] = 1001,\n'
                '      ["entity_type"] = "creature",\n'
                '      ["path"] = "generated/sounds/quests/q9101_progress_creature_1001.mp3",\n'
                '      ["quest_id"] = 9101,\n'
                '      ["sound_id"] = "q9101_progress_creature_1001",\n'
                '      ["speaker_key"] = "classic_era:creature:1001",\n'
                "    },\n"
            )
            mutated = content.replace(marker, dup_entry + "    " + marker, 1)
            lookup_path.write_text(mutated, encoding="utf-8")

            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_DUPLICATE_LOOKUP_KEY, report.error_codes)

    def test_04_val_audio_decode_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            mp3 = sorted((staged / "generated/sounds/quests").glob("*.mp3"))[0]
            mp3.write_bytes(b"CORRUPT_NOT_VALID_MP3_STREAM_BYTES")

            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_AUDIO_DECODE_FAILED, report.error_codes)

    def test_05_val_implausible_duration(self) -> None:
        # Case A: zero duration (<= 0.05s)
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            lengths_path = staged / "generated/sound-length-data.lua"
            lines = lengths_path.read_text(encoding="utf-8").splitlines()
            mutated = [
                line.split("=")[0] + "= 0.000," if "q9101_accept_creature_1001" in line else line
                for line in lines
            ]
            lengths_path.write_text("\n".join(mutated) + "\n", encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_IMPLAUSIBLE_DURATION, report.error_codes)

        # Case B: runaway duration (> 300.0s)
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            lengths_path = staged / "generated/sound-length-data.lua"
            lines = lengths_path.read_text(encoding="utf-8").splitlines()
            mutated = [
                line.split("=")[0] + "= 999.000," if "q9101_accept_creature_1001" in line else line
                for line in lines
            ]
            lengths_path.write_text("\n".join(mutated) + "\n", encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_IMPLAUSIBLE_DURATION, report.error_codes)

        # Case C: missing sound_id entry altogether
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            lengths_path = staged / "generated/sound-length-data.lua"
            lines = [
                line
                for line in lengths_path.read_text(encoding="utf-8").splitlines()
                if "q9101_accept_creature_1001" not in line
            ]
            lengths_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_IMPLAUSIBLE_DURATION, report.error_codes)

    def test_06_val_case_path_collision(self) -> None:
        # Case A: On case-sensitive filesystems, verify on-disk case collision detection
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            orig = sorted((staged / "generated/sounds/quests").glob("*.mp3"))[0]
            upper_twin = orig.with_name(orig.name.upper())
            if upper_twin.name == orig.name:
                self.fail("Expected lowercase sound filename for case collision test")
            if not upper_twin.exists():
                shutil.copyfile(orig, upper_twin)
                report = StagingValidator().validate(staged)
                self.assertFalse(report.passed)
                self.assertIn(VAL_CASE_PATH_COLLISION, report.error_codes)

        # Case B: Lookup-table case-only path collision works on every OS (incl. Windows NTFS)
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            lookup_path = staged / "generated/lookup-data.lua"
            content = lookup_path.read_text(encoding="utf-8")
            target_path = "generated/sounds/quests/q9101_accept_creature_1001.mp3"
            other_path = "generated/sounds/quests/q9101_progress_creature_1001.mp3"
            self.assertIn(target_path, content)
            self.assertIn(other_path, content)
            mutated = content.replace(other_path, target_path.upper(), 1)
            lookup_path.write_text(mutated, encoding="utf-8")

            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_CASE_PATH_COLLISION, report.error_codes)

    def test_07_val_path_escape(self) -> None:
        # Case A: symlink pointing outside staging root (when OS permits symlinks)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside_secret = root / "outside_secret.mp3"
            outside_secret.write_bytes(b"secret")
            staged = self._clone_staging(root / "stage")
            try:
                os.symlink(outside_secret, staged / "generated/sounds/quests/escaped_link.mp3")
            except OSError:
                pass
            else:
                report = StagingValidator().validate(staged)
                self.assertFalse(report.passed)
                self.assertIn(VAL_PATH_ESCAPE, report.error_codes)

        # Case B: '..' path traversal in lookup-data.lua
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            lookup_path = staged / "generated/lookup-data.lua"
            content = lookup_path.read_text(encoding="utf-8")
            mutated = content.replace(
                "generated/sounds/quests/q9101_accept_creature_1001.mp3",
                "../../../etc/passwd",
                1,
            )
            lookup_path.write_text(mutated, encoding="utf-8")

            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_PATH_ESCAPE, report.error_codes)

    def test_08_val_size_limit_exceeded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            report = StagingValidator(max_package_bytes=1024).validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_SIZE_LIMIT_EXCEEDED, report.error_codes)

    def test_missing_or_unrelated_model_and_source_metadata_blocks_staging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = self._clone_staging(Path(td))
            path = root / "generated/manifest.json"
            original = path.read_text("utf-8")
            audio = next(k for k in json.loads(original)["files"] if k.endswith(".mp3"))
            for keys, bad in (
                (("models",), []),
                (("models", 0, "license_id"), "unspecified"),
                (("models", 0, "disclosure_requirements"), []),
                (("models", 0, "provider_id"), ["wrong"]),
                (("voice_profiles",), None),
                (("voice_profiles", 0, "status"), "retired"),
                (("voice_profiles", 0, "rights_status"), "revoked"),
                (("voice_profiles", 0, "profile_revision_hash"), "abc"),
                (("corpus_snapshots",), []),
                (("corpus_snapshots", 0, "import_sha256"), "not a digest"),
                (("corpus_snapshots", 0, "license_notes"), ""),
                (("files", audio, "profile_id"), "wrong"),
                (("files", audio, "source_id"), None),
                (("files", audio, "model_revision"), "wrong"),
                (("target_clients",), []),
                (("known_limitations",), False),
                (("missing_count",), False),
                (("build_completeness",), "partial"),
                (("coverage", "total_utterances"), 20),
                (("coverage", "unplayed_progress_count"), 1),
                (("coverage", "unplayed_progress_count"), False),
                (("coverage", "completion_ratio"), 0.0),
                (("coverage", "counts_by_content_type"), {"complete": 3}),
                (("coverage", "counts_by_category"), {"quests": 2, "gossip": 1}),
            ):
                with self.subTest(field=keys):
                    data = json.loads(original)
                    node = data
                    for field in keys[:-1]:
                        node = node[field]
                    node[keys[-1]] = bad
                    path.write_text(json.dumps(data), encoding="utf-8")
                    report = StagingValidator().validate(root)
                    self.assertIn(VAL_MANIFEST_MISMATCH, report.error_codes)

    def test_empty_or_misleading_disclosures_and_ambiguous_json_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = self._clone_staging(Path(td))
            path = root / "generated/manifest.json"
            original = path.read_text("utf-8")
            ai, synthetic = json.loads(original)["disclosures"]
            for entries in (
                ["A trail", synthetic],
                [dict(ai, text="   "), synthetic],
                [dict(ai, text="A trail"), synthetic],
                [ai, dict(synthetic, text=None)],
                [ai, dict(synthetic, text="")],
                [ai, ai, synthetic],
            ):
                with self.subTest(entries=entries):
                    data = json.loads(original)
                    data["disclosures"] = entries
                    path.write_text(json.dumps(data), encoding="utf-8")
                    self.assertIn(
                        VAL_MISSING_DISCLOSURE, StagingValidator().validate(root).error_codes
                    )
            for prefix in ('"ai_generated":false,', '"unused":NaN,', '"unused":1e999,'):
                with self.subTest(prefix=prefix):
                    path.write_text(original.replace("{", "{" + prefix, 1), encoding="utf-8")
                    self.assertFalse(StagingValidator().validate(root).passed)

    def test_09_val_missing_disclosure(self) -> None:
        # Case A: ai_generated set to false
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            mpath = staged / "generated/manifest.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["ai_generated"] = False
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_MISSING_DISCLOSURE, report.error_codes)

        # Case B: empty disclosures list
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            mpath = staged / "generated/manifest.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["disclosures"] = []
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_MISSING_DISCLOSURE, report.error_codes)

        # Case C: recipe requiring fish_community_attribution without disclosure present
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            mpath = staged / "generated/manifest.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["models"].append(
                {
                    "provider_id": "fish-audio-drama-3",
                    "model_revision": "drama-3-v1",
                    "license_id": "Fish-Audio-Community-License",
                    "disclosure_requirements": ["fish_community_attribution"],
                }
            )
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_MISSING_DISCLOSURE, report.error_codes)

        # Case D: recipe requiring perth_watermark looked up via RecipeRegistry
        with tempfile.TemporaryDirectory() as td:
            staged = self._clone_staging(Path(td))
            mpath = staged / "generated/manifest.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["models"].append(
                {
                    "provider_id": "chatterbox-multilingual-v3",
                    "model_revision": "v3",
                    "license_id": "MIT",
                    "disclosure_requirements": [],
                }
            )
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
            report = StagingValidator().validate(staged)
            self.assertFalse(report.passed)
            self.assertIn(VAL_MISSING_DISCLOSURE, report.error_codes)


if __name__ == "__main__":
    unittest.main()
