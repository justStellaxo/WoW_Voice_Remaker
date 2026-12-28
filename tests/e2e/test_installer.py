"""Layer 5 tests for backup-safe atomic WoW AddOns installation and external receipts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.helpers import fixture_path, make_fake_wow_install
from wow_voice_remaker.domain import ExportValidationError, SecurityError
from wow_voice_remaker.export import (
    StagingValidator,
    get_export_adapter,
    install_addon_module,
    package_export_zip,
)
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.services import StudioService


class TestBackupSafeAtomicInstaller(unittest.TestCase):
    _base_tmp: tempfile.TemporaryDirectory[str]
    _proj_root: Path
    _build_id: str
    _staging_dir: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._base_tmp = tempfile.TemporaryDirectory(prefix="wvr_installer_base_")
        base = Path(cls._base_tmp.name)
        cls._proj_root = base / "proj"

        src = fixture_path("vertical_slice", "voiceover_sample.csv")
        lines = src.read_text(encoding="utf-8").splitlines()
        mini_csv = base / "mini_3.csv"
        mini_csv.write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")

        with StudioService.init_project(
            cls._proj_root,
            name="Installer Test Project",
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
            svc.prepare_text(auto_approve_deterministic=True, reviewed_by="inst-tester")
            svc.seed_archetypes(auto_approve=True, reviewed_by="inst-tester")
            svc.assign_voices()
            svc.build_render_queue(only_approved_revisions=True)
            svc.run_render_queue(tts_provider=SyntheticTTSProvider())
            svc.master_succeeded_jobs()
            svc.run_qc(asr_provider=MockASRProvider())
            svc.approve_passing_artifacts("inst-tester")
            exp = svc.build_export(adapter_id="classic_era_voiceover")
            cls._build_id = exp["build_id"]
            cls._staging_dir = Path(exp["staging_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._base_tmp.cleanup()

    def test_atomic_install_creates_backup_and_external_receipt(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wvr_wow_fake_") as td:
            tmp = Path(td)
            wow_root = make_fake_wow_install(
                tmp,
                flavor_dir="_classic_era_",
                addon_name="AI_VoiceOverData_Classic",
            )
            addons_dir = wow_root / "_classic_era_" / "Interface" / "AddOns"
            existing_addon = addons_dir / "AI_VoiceOverData_Classic"
            sentinel = existing_addon / "OLD_VERSION_SENTINEL.txt"
            sentinel.write_text("previous-pack-v0", encoding="utf-8")

            backup_root = tmp / "backups"
            receipt_dir = tmp / "receipts"

            # Clone staging so we test real atomic move (`keep_staging=False`)
            staged_copy = tmp / "staging_work" / "AI_VoiceOverData_Classic"
            shutil.copytree(self._staging_dir, staged_copy)

            receipt = install_addon_module(
                staged_copy,
                addons_dir,
                backup_root,
                receipt_dir,
                build_id=self._build_id,
                keep_staging=False,
            )

            # 1. Timestamped backup exists outside Interface/AddOns and preserves sentinel
            self.assertIsNotNone(receipt.backup_path)
            backup_path = Path(receipt.backup_path)  # type: ignore[arg-type]
            self.assertTrue(backup_path.is_dir())
            self.assertFalse(backup_path.resolve().is_relative_to(addons_dir.resolve()))
            self.assertTrue((backup_path / "OLD_VERSION_SENTINEL.txt").is_file())
            self.assertEqual(
                (backup_path / "OLD_VERSION_SENTINEL.txt").read_text(encoding="utf-8"),
                "previous-pack-v0",
            )

            # 2. Live addon directory has the new validated module intact (no old sentinel)
            live_addon = Path(receipt.installed_path)
            self.assertEqual(live_addon, addons_dir / "AI_VoiceOverData_Classic")
            self.assertFalse((live_addon / "OLD_VERSION_SENTINEL.txt").exists())
            self.assertTrue((live_addon / "AI_VoiceOverData_Classic.toc").is_file())
            self.assertTrue((live_addon / "generated/lookup-data.lua").is_file())
            self.assertTrue((live_addon / "generated/sound-length-data.lua").is_file())
            self.assertTrue((live_addon / "generated/manifest.json").is_file())
            self.assertEqual(len(list((live_addon / "generated/sounds/quests").glob("*.mp3"))), 3)

            # Staging dir was atomically moved into place
            self.assertFalse(staged_copy.exists())

            # 3. Installation receipt JSON lives outside Interface/AddOns
            receipt_path = Path(receipt.receipt_path)
            self.assertTrue(receipt_path.is_file())
            self.assertFalse(receipt_path.resolve().is_relative_to(addons_dir.resolve()))
            receipt_json = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt_json["module_name"], "AI_VoiceOverData_Classic")
            self.assertEqual(receipt_json["build_id"], self._build_id)
            self.assertEqual(receipt_json["backup_path"], str(backup_path))
            self.assertFalse(receipt_json["use_symlink"])
            self.assertEqual(len(receipt_json["manifest_sha256"]), 64)

    def test_studio_service_install_export_keeps_staging_and_backs_up(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wvr_svc_inst_") as td:
            tmp = Path(td)
            wow_root = make_fake_wow_install(
                tmp,
                flavor_dir="_classic_era_",
                addon_name="AI_VoiceOverData_Classic",
            )
            addons_dir = wow_root / "_classic_era_" / "Interface" / "AddOns"
            (addons_dir / "AI_VoiceOverData_Classic" / "SENTINEL.txt").write_text(
                "old-sentinel", encoding="utf-8"
            )

            with StudioService.open(self._proj_root) as svc:
                receipt = svc.install_export(self._build_id, addons_dir)

            self.assertIsNotNone(receipt.backup_path)
            assert receipt.backup_path is not None
            self.assertTrue((Path(receipt.backup_path) / "SENTINEL.txt").is_file())
            self.assertTrue(Path(receipt.receipt_path).is_file())
            self.assertFalse(
                Path(receipt.receipt_path).resolve().is_relative_to(addons_dir.resolve())
            )
            self.assertTrue(self._staging_dir.is_dir())  # keep_staging=True preserved build

    def test_invalid_staging_refuses_install_and_preserves_existing_addon(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wvr_inst_invalid_") as td:
            tmp = Path(td)
            wow_root = make_fake_wow_install(
                tmp,
                flavor_dir="_classic_era_",
                addon_name="AI_VoiceOverData_Classic",
            )
            addons_dir = wow_root / "_classic_era_" / "Interface" / "AddOns"
            sentinel = addons_dir / "AI_VoiceOverData_Classic" / "KEEP_ME.txt"
            sentinel.write_text("intact", encoding="utf-8")

            bad_stage = tmp / "bad_stage" / "AI_VoiceOverData_Classic"
            shutil.copytree(self._staging_dir, bad_stage)
            (bad_stage / "AI_VoiceOverData_Classic.toc").unlink()

            with self.assertRaises(ExportValidationError):
                install_addon_module(
                    bad_stage,
                    addons_dir,
                    tmp / "backups",
                    tmp / "receipts",
                )
            # Live addon must remain completely untouched
            self.assertTrue(sentinel.is_file())
            self.assertFalse((tmp / "backups").exists())

    def test_rejects_backup_or_receipt_inside_addons_dir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wvr_inst_sec_") as td:
            tmp = Path(td)
            wow_root = make_fake_wow_install(tmp, flavor_dir="_classic_era_")
            addons_dir = wow_root / "_classic_era_" / "Interface" / "AddOns"

            with self.assertRaises(SecurityError):
                install_addon_module(
                    self._staging_dir,
                    addons_dir,
                    addons_dir / "_backups",
                    tmp / "receipts",
                    keep_staging=True,
                )
            with self.assertRaises(SecurityError):
                install_addon_module(
                    self._staging_dir,
                    addons_dir,
                    tmp / "backups",
                    addons_dir / "_receipts",
                    keep_staging=True,
                )

    def test_manifest_binds_file_bytes_and_directory_contents(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = shutil.copytree(self._staging_dir, root / self._staging_dir.name)
            extra = stage / "untracked.txt"
            extra.write_text("untracked", encoding="utf-8")
            with self.assertRaises(ExportValidationError):
                package_export_zip(stage, root / "extra.zip")
            self.assertFalse((root / "extra.zip").exists())
            extra.unlink()
            toc = stage / f"{stage.name}.toc"
            original = toc.read_bytes()
            toc.write_bytes(original.replace(b"Author:", b"Editor:"))
            self.assertNotEqual(toc.read_bytes(), original)
            report = StagingValidator().validate(stage)
            self.assertIn("VAL_MANIFEST_MISMATCH", report.error_codes)
            with self.assertRaises(ExportValidationError):
                install_addon_module(stage, root / "AddOns", root / "backups", root / "receipts")
            self.assertFalse((root / "AddOns").exists())

    def test_recorded_build_rejects_replaced_manifest_before_packaging_or_install(self) -> None:
        with tempfile.TemporaryDirectory() as td, StudioService.open(self._proj_root) as svc:
            root = Path(td)
            manifest = self._staging_dir / "generated/manifest.json"
            original = manifest.read_bytes()
            try:
                manifest.write_bytes(original + b" ")
                with self.assertRaises(ExportValidationError):
                    svc.package_export(self._build_id, root / "changed.zip")
                with self.assertRaises(ExportValidationError):
                    svc.install_export(self._build_id, root / "AddOns")
                self.assertFalse((root / "AddOns").exists())
                self.assertFalse((root / "changed.zip").exists())
            finally:
                manifest.write_bytes(original)

    def test_invalid_module_identity_and_null_manifest_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = shutil.copytree(self._staging_dir, root / self._staging_dir.name)
            manifest = stage / "generated/manifest.json"
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            meta["module_name"] = "UnrelatedAddon"
            for value in (meta, None):
                manifest.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(value=type(value)), self.assertRaises(ExportValidationError):
                    install_addon_module(
                        stage, root / "AddOns", root / "backups", root / "receipts",
                        keep_staging=True,
                    )
                self.assertFalse((root / "AddOns").exists())

    def test_zip_cannot_replace_files_inside_staging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stage = shutil.copytree(self._staging_dir, Path(td) / self._staging_dir.name)
            with self.assertRaises(SecurityError):
                package_export_zip(stage, stage / "pack.zip")
            self.assertFalse((stage / "pack.zip").exists())

    def test_receipt_failure_restores_old_install_and_preserves_staging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stage = shutil.copytree(self._staging_dir, root / self._staging_dir.name)
            addons = root / "AddOns"
            live = addons / stage.name
            live.mkdir(parents=True)
            (live / "old.txt").write_text("original", encoding="utf-8")
            replace = os.replace

            def fail_receipt(src: Path, dst: Path) -> None:
                if Path(dst).parent.samefile(root / "receipts"):
                    raise OSError("receipt failure")
                replace(src, dst)

            with patch("os.replace", side_effect=fail_receipt):
                with self.assertRaisesRegex(OSError, "receipt failure"):
                    install_addon_module(stage, addons, root / "backups", root / "receipts")
            self.assertTrue(stage.is_dir())
            self.assertEqual((live / "old.txt").read_text(encoding="utf-8"), "original")
            self.assertEqual(list(addons.iterdir()), [live])
            self.assertFalse(list((root / "receipts").iterdir()))

    def test_failed_upgrade_keeps_previous_development_link(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            addons = root / "AddOns"
            addons.mkdir()
            live = addons / self._staging_dir.name
            previous = root / "previous"
            previous.mkdir()
            try:
                live.symlink_to(previous, target_is_directory=True)
            except OSError as exc:
                if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Symlink privilege not available on Windows")
                raise
            with patch("os.symlink", side_effect=OSError("cannot link")):
                with self.assertRaisesRegex(OSError, "cannot link"):
                    install_addon_module(
                        self._staging_dir, addons, root / "backups", root / "receipts",
                        use_symlink=True,
                    )
            self.assertTrue(live.is_symlink())
            self.assertEqual(live.resolve(), previous.resolve())

    def test_export_never_deletes_an_existing_or_external_build(self) -> None:
        with StudioService.open(self._proj_root) as svc:
            adapter = get_export_adapter("classic_era_voiceover")
            for build_id, error in (
                (self._build_id, ExportValidationError),
                ("../other", SecurityError),
            ):
                with self.subTest(build_id=build_id), self.assertRaises(error):
                    adapter.stage_build(
                        svc.db, svc.artifact_store, svc.project_id, svc.paths.staging_dir,
                        build_id=build_id,
                    )
            self.assertTrue((self._staging_dir / "generated/manifest.json").is_file())

    def test_partial_build_still_needs_audio_in_the_correct_client_preset(self) -> None:
        with StudioService.open(self._proj_root) as svc:
            try:
                svc.db.execute("UPDATE render_job SET mastering_preset_id='legacy_243_mp3_cbr'")
                with self.assertRaises(ExportValidationError):
                    svc.build_export(allow_partial=True)
            finally:
                svc.db.execute(
                    "UPDATE render_job SET mastering_preset_id='classic_voiceover_mp3_64k'"
                )

    def test_dev_symlink_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="wvr_inst_sym_") as td:
            tmp = Path(td)
            wow_root = make_fake_wow_install(tmp, flavor_dir="_classic_era_")
            addons_dir = wow_root / "_classic_era_" / "Interface" / "AddOns"

            try:
                receipt = install_addon_module(
                    self._staging_dir,
                    addons_dir,
                    tmp / "backups",
                    tmp / "receipts",
                    use_symlink=True,
                )
            except OSError as exc:
                if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Symlink privilege not available on Windows")
                raise
            live = Path(receipt.installed_path)
            self.assertTrue(live.is_symlink())
            self.assertEqual(live.resolve(), self._staging_dir.resolve())
            self.assertTrue(receipt.use_symlink)


if __name__ == "__main__":
    unittest.main()
