"""A divided TBC pack is validated, resolved by the player, packaged and installed as one."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tests.helpers import fixture_path, run_cli_capture, temp_dir
from wow_voice_remaker.domain import ExportValidationError, sha256_file
from wow_voice_remaker.export import (
    StagingValidator,
    get_export_adapter,
    install_addon_module,
    query_approved_export_records,
)
from wow_voice_remaker.services import StudioService

try:
    from lupa.lua51 import LuaRuntime
except ImportError:
    LuaRuntime = None

BASE = "AI_VoiceOverData_Legacy243"

# The lookup rules of the pinned v1 player, with exact instead of fuzzy text matching.
PLAYER = """
VoiceOver = {DataModules = {modules = {}, names = {}}}
local DM = VoiceOver.DataModules
function DM:Register(name, module)
  assert(not self.names[name])
  self.names[name] = true
  table.insert(self.modules, {name = name, data = module})
  table.sort(self.modules, function(a, b) return a.name < b.name end)
end
function quest_id(event, title, speaker, text)
  local entries = {}
  for _, module in ipairs(DM.modules) do
    local found = module.data.QuestIDLookup[event][title]
    if type(found) == "number" then return found end
    found = found and found[speaker]
    if type(found) == "number" then return found end
    for key, id in pairs(found or {}) do entries[key] = entries[key] or id end
  end
  return entries[text]
end
function gossip_key(index, speaker, text)
  for _, module in ipairs(DM.modules) do
    local lines = module.data[index][speaker]
    if lines and lines[text] then return lines[text] end
  end
end
function sound(key)
  for _, module in ipairs(DM.modules) do
    if module.data.SoundLengthLookupByFileName[key] then
      return module.name .. "\\\\" .. module.data:GetSoundPath(key)
    end
  end
end
"""


class SplitExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="wvr_split_e2e_")
        cls.root = Path(cls._tmp.name) / "studio"
        with StudioService.init_project(cls.root, game_flavor="legacy_2_4_3") as svc:
            csv = svc.apply_corpus(
                "voiceover_csv", fixture_path("tbc_slice", "voiceover_tbc_sample.csv")
            )
            svc.apply_corpus(
                "cmangos_extract", fixture_path("tbc_slice", "cmangos_tbc_extract_sample.json")
            )
            for conflict in svc.list_conflicts():
                svc.resolve_conflict(conflict.id, csv.source_id, "reviewer")
            svc.prepare_text(auto_approve_deterministic=True)
            svc.seed_archetypes(auto_approve=True, reviewed_by="reviewer")
            # Neutral wording for player names needs an explicit review.
            for line in svc.list_utterances():
                if line["revision_approval_status"] != "approved":
                    svc.approve_script_revision(line["latest_revision_id"], "reviewer")
            svc.build_render_queue()
            svc.run_render_queue()
            svc.master_succeeded_jobs(max_workers=2)
            svc.run_qc()
            svc.approve_passing_artifacts("reviewer")
            cls.whole = svc.build_export()
            cls.split = svc.build_export(max_module_clips=5)
        cls.stage = Path(cls.split["staging_dir"])
        cls.names = cls.split["module_names"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = self.enterContext(temp_dir("wvr_split_case_"))
        self.addons = self.tmp / "AddOns"

    def _copy(self) -> Path:
        return shutil.copytree(self.stage, self.tmp / self.stage.name)

    def _install(self, build: dict, **options):
        with StudioService.open(self.root) as svc:
            return svc.install_export(build["build_id"], self.addons, **options)

    def _installed(self) -> list[str]:
        return sorted(path.name for path in self.addons.iterdir())

    def _manifests(self, stage: Path) -> list[dict]:
        return [
            json.loads((stage / name / "generated/manifest.json").read_text(encoding="utf-8"))
            for name in self.names
        ]

    def test_build_reports_and_records_every_module(self) -> None:
        self.assertEqual(self.names, [f"{BASE}_P{i:02d}" for i in range(1, len(self.names) + 1)])
        self.assertGreater(len(self.names), 2)
        self.assertEqual(self.split["exported_count"], self.whole["exported_count"])
        manifests = self._manifests(self.stage)
        counts = [m["coverage"]["exported_count"] for m in manifests]
        self.assertEqual(sum(counts), 14)
        self.assertLessEqual(max(counts), 5)
        for number, manifest in enumerate(manifests, start=1):
            self.assertEqual(manifest["module_set"], {
                "part": number, "parts": len(self.names), "exported_count": 14,
            })
            self.assertEqual(manifest["coverage"]["total_utterances"], 14)
            self.assertEqual(manifest["coverage"]["completion_ratio"], 1.0)
        self.assertNotIn("module_set", json.loads(
            (Path(self.whole["staging_dir"]) / "generated/manifest.json").read_text("utf-8")
        ))
        report = StagingValidator().validate(self.stage)
        self.assertTrue(report.passed, report.issues)
        self.assertEqual(report.checked_audio_files, 14)

    def test_same_input_gives_the_same_modules(self) -> None:
        with StudioService.open(self.root) as svc:
            again = svc.build_export(max_module_clips=5)
            single = svc.build_export(max_module_clips=14)
        self.assertEqual(again["module_names"], self.names)
        self.assertEqual(single["module_names"], [BASE])
        for path in self.stage.rglob("*"):
            if path.is_file() and path.name != "manifest.json":
                other = Path(again["staging_dir"]) / path.relative_to(self.stage)
                self.assertEqual(sha256_file(other), sha256_file(path), path)

    @unittest.skipUnless(LuaRuntime, "Install the dev extra for Lua 5.1 integration")
    def test_player_finds_every_line_in_the_installed_modules(self) -> None:
        self._install(self.split)
        lua = LuaRuntime(register_eval=False, register_builtins=False)
        lua.execute(PLAYER)
        # Addons load in any order, and all of them share one global environment.
        for name in reversed(self.names):
            for file in (
                "generated/lookup-data.lua", "generated/sound-length-data.lua", "Module.lua"
            ):
                lua.execute((self.addons / name / file).read_text(encoding="utf-8"))
        with StudioService.open(self.root) as svc:
            records, *_ = query_approved_export_records(
                db=svc.db, artifact_store=svc.artifact_store, project_id=svc.project_id,
                spec=get_export_adapter("legacy_2_4_3").spec, locale="enUS",
            )
        api = lua.globals()
        for record in records:
            name = record.npc_name.replace('"', "'")
            if record.content_type == "gossip":
                actor = "Object" if record.entity_type == "gameobject" else "NPC"
                index = f"GossipLookupBy{actor}"
                key = api.gossip_key(f"{index}ID", record.entity_id, record.source_text)
                self.assertEqual(key, record.sound_id)
                self.assertEqual(api.gossip_key(f"{index}Name", name, record.source_text), key)
            else:
                words = record.source_text.split()
                text = " ".join(words[:15] + words[-15:]).replace('"', "'")
                title = record.quest_title.replace('"', "'")
                quest = api.quest_id(record.content_type, title, name, text)
                self.assertEqual(quest, record.quest_id, title)
                key = f"{quest}-{record.content_type}"
            path = self.addons / api.sound(key).replace("\\", "/")
            self.assertEqual(path.name, Path(record.staged_rel_path).name)
            self.assertEqual(sha256_file(path), record.artifact_sha256)
        self.assertEqual(len(records), 14)

    def test_validator_rejects_incomplete_or_competing_modules(self) -> None:
        def codes(stage: Path) -> tuple[str, ...]:
            return StagingValidator().validate(stage).error_codes

        stage = self._copy()
        shutil.rmtree(stage / self.names[1])
        self.assertEqual(codes(stage), ("VAL_MANIFEST_MISMATCH",))
        shutil.rmtree(stage)

        # One changed file fails the build and names the module.
        stage = self._copy()
        toc = stage / self.names[1] / f"{self.names[1]}.toc"
        toc.write_text(toc.read_text("utf-8").replace("Author:", "Editor:"), "utf-8")
        report = StagingValidator().validate(stage)
        self.assertIn("VAL_MANIFEST_MISMATCH", report.error_codes)
        self.assertTrue(all(str(i.path).startswith(self.names[1]) for i in report.issues))
        shutil.rmtree(stage)

        # A module of another build with the same position.
        stage = self._copy()
        path = stage / self.names[0] / "generated/manifest.json"
        manifest = json.loads(path.read_text("utf-8"))
        path.write_text(json.dumps({**manifest, "build_id": "exp-other"}), "utf-8")
        self.assertEqual(codes(stage), ("VAL_MANIFEST_MISMATCH",))
        shutil.rmtree(stage)

        # A file next to the modules means this is no longer the recorded build.
        stage = self._copy()
        (stage / "notes.txt").write_text("x", encoding="utf-8")
        self.assertFalse(StagingValidator().validate(stage).passed)

    def test_validator_rejects_a_title_shared_between_modules(self) -> None:
        def careless(records, **_limits):
            return [[r] for r in records]

        with StudioService.open(self.root) as svc, patch(
            "wow_voice_remaker.export.voiceover_classic.plan_modules", careless
        ), self.assertRaises(ExportValidationError) as caught:
            svc.build_export()
        self.assertEqual(caught.exception.error_codes, ("VAL_DUPLICATE_LOOKUP_KEY",))

    def test_package_has_one_archive_per_module(self) -> None:
        with StudioService.open(self.root) as svc:
            out = svc.package_export(self.split["build_id"], self.tmp / "pack.zip")
            first = {p.name: sha256_file(p) for p in out.iterdir()}
            self.assertEqual(svc.package_export(self.split["build_id"], self.tmp / "pack.zip"), out)
            self.assertEqual({p.name: sha256_file(p) for p in out.iterdir()}, first)
            self.assertIn(str(out), [b["zip_path"] for b in svc.list_exports()])
            (out / "old.zip").write_bytes(b"other")
            with self.assertRaisesRegex(ExportValidationError, "other files"):
                svc.package_export(self.split["build_id"], self.tmp / "pack.zip")
        self.assertEqual(out, self.tmp / "pack")
        self.assertEqual(sorted(first), [f"{name}.zip" for name in self.names])
        for name in self.names:
            with zipfile.ZipFile(out / f"{name}.zip") as archive:
                self.assertEqual({n.split("/")[0] for n in archive.namelist()}, {name})

    def test_install_replaces_whole_and_divided_packs_with_backups(self) -> None:
        other = self.addons / "AI_VoiceOverData_TBC"
        other.mkdir(parents=True)
        self._install(self.whole)
        receipt = self._install(self.split)
        self.assertEqual(self._installed(), sorted([*self.names, other.name]))
        self.assertEqual([Path(p).name for p in receipt.installed_paths], self.names)
        self.assertEqual(receipt.module_name, BASE)
        self.assertEqual(receipt.manifest_sha256, self.split["manifest_sha256"])
        self.assertEqual(len(receipt.backup_paths), 1)
        self.assertTrue((Path(receipt.backup_paths[0]) / f"{BASE}.toc").is_file())

        receipt = self._install(self.whole)
        self.assertEqual(self._installed(), sorted([BASE, other.name]))
        self.assertEqual(len(receipt.backup_paths), len(self.names))
        self.assertTrue(all(Path(p).is_dir() for p in receipt.backup_paths))
        saved = json.loads(Path(receipt.receipt_path).read_text("utf-8"))
        self.assertEqual(saved["backup_paths"], list(receipt.backup_paths))

    def test_failed_swap_restores_every_previous_module(self) -> None:
        self._install(self.whole)
        before = {p: sha256_file(p) for p in self.addons.rglob("*") if p.is_file()}
        replace = os.replace
        for failing in (self.names[0], self.names[-1], "install-"):
            def fail(src, dst, failing=failing):
                if Path(dst).name.startswith(failing) and "previous" not in str(dst):
                    raise OSError("disk full")
                replace(src, dst)

            with self.subTest(failing=failing), patch("os.replace", side_effect=fail):
                with self.assertRaisesRegex(OSError, "disk full"):
                    self._install(self.split)
                after = {p: sha256_file(p) for p in self.addons.rglob("*") if p.is_file()}
                self.assertEqual(after, before)
                self.assertEqual(self._installed(), [BASE])

    def test_single_module_of_a_set_is_not_installed_alone(self) -> None:
        with self.assertRaisesRegex(ExportValidationError, "complete build folder"):
            install_addon_module(
                self.stage / self.names[0], self.addons, self.tmp / "b", self.tmp / "r",
                keep_staging=True,
            )
        self.assertFalse(self.addons.exists())

    def test_changed_module_or_approval_blocks_the_recorded_build(self) -> None:
        manifest = self.stage / self.names[-1] / "generated/manifest.json"
        original = manifest.read_bytes()
        try:
            manifest.write_bytes(original + b" ")
            with self.assertRaisesRegex(ExportValidationError, "differs from the recorded"):
                self._install(self.split)
        finally:
            manifest.write_bytes(original)
        with StudioService.open(self.root) as svc:
            artifact = svc.db.fetchone(
                "SELECT delivery_artifact_id AS id FROM render_job WHERE state = 'approved'"
            )["id"]
            svc.db.execute(
                "UPDATE artifact SET approval_status = 'rejected' WHERE id = ?", (artifact,)
            )
            try:
                with self.assertRaisesRegex(ExportValidationError, "approvals have changed"):
                    svc.install_export(self.split["build_id"], self.addons)
            finally:
                svc.db.execute(
                    "UPDATE artifact SET approval_status = 'approved' WHERE id = ?",
                    (artifact,),
                )

    def test_cli_and_api_offer_the_same_limits(self) -> None:
        from wow_voice_remaker.security.secrets import MemorySecretStore
        from wow_voice_remaker.server.api import StudioAPIServer

        code, out, err = run_cli_capture([
            "export", "build", "--project", str(self.root), "--split-clips", "5", "--json"
        ])
        self.assertEqual(code, 0, err)
        built = json.loads(out)
        self.assertEqual(built["module_names"], self.names)
        code, _, err = run_cli_capture(["export", "validate", "--staging", built["staging_dir"]])
        self.assertEqual(code, 0, err)
        code, _, err = run_cli_capture([
            "export", "build", "--project", str(self.root), "--split-audio-bytes", "10"
        ])
        self.assertEqual(code, 2)
        self.assertIn("Raise the module limit", err)

        server = StudioAPIServer(
            models_root=self.tmp / "models", secret_store=MemorySecretStore()
        )
        self.addCleanup(server.shutdown)
        with contextlib.redirect_stderr(io.StringIO()):
            server._dispatch("POST", "/api/project/open", {"project_root": str(self.root)})
            built = server._dispatch("POST", "/api/export/build", {"max_module_clips": 5})[1]
        self.assertEqual(built["build"]["module_names"], self.names)


if __name__ == "__main__":
    unittest.main()
