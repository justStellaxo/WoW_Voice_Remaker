"""Layer 5 E2E tests: full 200-line corpus prep, 50-line golden export, ZIP, bake-off, and CLI."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from tests.helpers import fixture_path, recipe_path, run_cli_capture, temp_dir
from wow_voice_remaker.corpus.lua_parser import parse_lua_assignments
from wow_voice_remaker.domain import (
    AssignmentScope,
    CreationMethod,
    DynamicVarPolicy,
    ExportValidationError,
    ProfileStatus,
    QCStatus,
    RemakerError,
    sha256_file,
)
from wow_voice_remaker.export import (
    AI_GENERATED_DISCLOSURE_CODE,
    get_export_adapter,
    list_export_adapters,
)
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.security.archives import extract_zip_safely
from wow_voice_remaker.services import StudioService

GOLDEN_DIR = fixture_path("vertical_slice", "golden_exports", "classic_era_voiceover")


def _write_csv_slice(dest_path: Path, num_rows: int) -> Path:
    src = fixture_path("vertical_slice", "voiceover_sample.csv")
    lines = src.read_text(encoding="utf-8").splitlines()
    dest_path.write_text("\n".join(lines[: num_rows + 1]) + "\n", encoding="utf-8")
    return dest_path


class TestVerticalSliceE2E(unittest.TestCase):
    def test_full_200_line_corpus_import_conflicts_text_and_voices(self) -> None:
        """All 200 lines import, detect/resolve conflicts, normalize, and assign cleanly."""
        with temp_dir("wvr_e2e_200_") as tmp:
            with StudioService.init_project(
                tmp / "proj_200",
                name="Sunreach Full 200",
                game_flavor="classic_era",
                locale="enUS",
            ) as svc:
                # 1. Inspect + apply full 200-line CSV
                csv_path = fixture_path("vertical_slice", "voiceover_sample.csv")
                inspect_csv = svc.inspect_corpus(
                    "voiceover_csv",
                    csv_path,
                    source_name="vertical_slice_200",
                    upstream_revision="2026.12",
                    license_notes="100% original synthetic test fixture",
                )
                self.assertEqual(inspect_csv.npc_total, 20)
                self.assertEqual(inspect_csv.utterance_total, 200)
                self.assertEqual(svc.list_sources(), [])  # inspect wrote nothing

                apply_csv = svc.apply_corpus(
                    "voiceover_csv",
                    csv_path,
                    source_name="vertical_slice_200",
                    upstream_revision="2026.12",
                    license_notes="100% original synthetic test fixture",
                )
                self.assertEqual(apply_csv.npcs_inserted, 20)
                self.assertEqual(apply_csv.utterances_inserted, 200)

                # 2. Inspect + apply CMaNGOS sample -> verify 2 intentional conflicts
                cmangos_path = fixture_path("vertical_slice", "cmangos_extract_sample.json")
                inspect_cm = svc.inspect_corpus(
                    "cmangos_extract",
                    cmangos_path,
                    source_name="cmangos_synthetic",
                    upstream_revision="cmangos-2026.12",
                    license_notes="100% original synthetic CMaNGOS-shaped fixture",
                )
                self.assertEqual(len(inspect_cm.conflicts), 2)

                apply_cm = svc.apply_corpus(
                    "cmangos_extract",
                    cmangos_path,
                    source_name="cmangos_synthetic",
                    upstream_revision="cmangos-2026.12",
                    license_notes="100% original synthetic CMaNGOS-shaped fixture",
                )
                self.assertEqual(apply_cm.conflicts_recorded, 2)
                open_conflicts = svc.list_conflicts(status="open")
                self.assertEqual(len(open_conflicts), 2)

                # Resolve both conflicts explicitly choosing the VoiceOver CSV source
                for conflict in open_conflicts:
                    resolved = svc.resolve_conflict(
                        conflict.id,
                        apply_csv.source_id,
                        resolved_by="e2e-reviewer",
                        resolution_note="Keep VoiceOver CSV as primary baseline",
                    )
                    self.assertEqual(resolved.status, "resolved")
                self.assertEqual(svc.list_conflicts(status="open"), [])

                # 3. Import versioned display_model_map and resolve NPC 1019's race/sex
                dmm_res = svc.import_display_model_map(
                    fixture_path("vertical_slice", "display_model_map.json")
                )
                self.assertGreaterEqual(dmm_res["resolution_report"]["npcs_resolved"], 1)

                # 4. Import pronunciations & run deterministic 6-stage text prep across 200+ lines
                pron_count = svc.import_pronunciations(recipe_path("sample_pronunciations.json"))
                self.assertGreaterEqual(pron_count, 20)
                prep = svc.prepare_text(policy=DynamicVarPolicy.STRICT_NEUTRAL)
                self.assertGreaterEqual(prep["prepared_count"], 200)
                # Unsupported $Z and $P tokens must be gated to needs_review
                self.assertEqual(prep["needs_review_count"], 2)

                # Verify immutable source_text vs edited speech revision
                utts = svc.list_utterances(limit=5)
                self.assertEqual(len(utts), 5)
                first_utt_id = utts[0]["id"]
                orig_source = utts[0]["source_text"]
                edited = svc.update_revision_text(
                    first_utt_id,
                    "Edited spoken line for verification.",
                    reviewed_by="e2e-reviewer",
                )
                self.assertEqual(edited["revision_number"], 2)
                detail = svc.get_utterance_detail(first_utt_id)
                self.assertEqual(detail["utterance"]["source_text"], orig_source)

                # 5. Seed fantasy archetypes + exact override and verify all NPCs resolve cleanly
                profiles = svc.seed_archetypes(auto_approve=True, reviewed_by="e2e-reviewer")
                self.assertGreaterEqual(len(profiles), 36)

                custom_vp = svc.create_voice_profile(
                    slug="marshal-aldric-exact",
                    display_name="Marshal Aldric Exact",
                    description="Heroic commander voice",
                    creation_method=CreationMethod.VOICE_DESIGN,
                    rights_status="original_design",
                    consent_notes="Original synthetic voice design",
                    design_instruction="Deep commanding highland marshal baritone",
                    status=ProfileStatus.APPROVED,
                    reviewed_by="e2e-reviewer",
                )
                svc.add_voice_assignment(
                    AssignmentScope.EXACT_NPC,
                    "classic_era:creature:1001",
                    custom_vp["id"],
                    priority=10,
                    reason="Heroic exact cast",
                )

                resolutions = svc.assign_voices()
                self.assertGreaterEqual(len(resolutions), 20)
                aldric = svc.explain_voice_assignment("classic_era:creature:1001")
                self.assertEqual(aldric.winning_scope, AssignmentScope.EXACT_NPC)
                self.assertEqual(aldric.voice_profile_id, custom_vp["id"])

                chronicle = svc.explain_voice_assignment("classic_era:gameobject:1020")
                self.assertEqual(chronicle.winning_scope, AssignmentScope.NARRATOR)

                cov = svc.coverage_report()
                self.assertGreaterEqual(cov.total_utterances, 200)
                self.assertEqual(cov.open_conflicts, 0)
                self.assertEqual(cov.resolved_conflicts, 2)

                # Verify OMIT_DYNAMIC policy counts dynamic exclusions in coverage
                prep_omit = svc.prepare_text(policy=DynamicVarPolicy.OMIT_DYNAMIC)
                self.assertGreater(prep_omit["excluded_dynamic_count"], 0)
                cov_omit = svc.coverage_report()
                self.assertEqual(cov_omit.dynamic_exclusions, prep_omit["excluded_dynamic_count"])

    def test_50_line_vertical_slice_e2e_golden_export_and_package(self) -> None:
        """Full 50-line slice: worker, real FFmpeg, QC, approval gate, golden check, ZIP."""
        with temp_dir("wvr_e2e_50_") as tmp:
            slice_csv = _write_csv_slice(tmp / "voiceover_50.csv", 50)

            with StudioService.init_project(
                tmp / "proj_50",
                name="Classic 50 Golden",
                game_flavor="classic_era",
                locale="enUS",
            ) as svc:
                apply_rep = svc.apply_corpus(
                    "voiceover_csv",
                    slice_csv,
                    source_name="vertical_slice_50",
                    upstream_revision="v1",
                    license_notes="100% original synthetic test fixture",
                )
                self.assertEqual(apply_rep.utterances_inserted, 50)

                svc.import_pronunciations(recipe_path("sample_pronunciations.json"))
                prep = svc.prepare_text(auto_approve_deterministic=True, reviewed_by="e2e-tester")
                self.assertEqual(prep["prepared_count"], 50)
                self.assertEqual(prep["approved_count"], 50)

                svc.seed_archetypes(auto_approve=True, reviewed_by="e2e-tester")
                resolutions = svc.assign_voices()
                self.assertEqual(len(resolutions), 5)

                qbuild = svc.build_render_queue(only_approved_revisions=True)
                self.assertEqual(qbuild.created, 50)
                self.assertEqual(qbuild.cache_hits, 0)

                # Real spawned SyntheticTTSWorker subprocess
                qrun = svc.run_render_queue_subprocess(batch_size=16, max_workers=4)
                self.assertEqual(qrun.succeeded, 50)
                self.assertEqual(qrun.failed, 0)

                # Real FFmpeg mastering
                master_res = svc.master_succeeded_jobs()
                self.assertEqual(master_res["mastered_count"], 50)
                self.assertEqual(master_res["failed_count"], 0)

                # Real Signal QC + MockASRProvider
                qc_res = svc.run_qc(asr_provider=MockASRProvider())
                self.assertEqual(qc_res["evaluated"], 50)
                self.assertEqual(qc_res["failed"], 0)
                self.assertEqual(qc_res["passed"] + qc_res["warning"], 50)

                # Pure build invariant: unapproved delivery artifacts block complete export
                with self.assertRaises(ExportValidationError) as ctx:
                    svc.build_export(adapter_id="classic_era_voiceover", allow_partial=False)
                self.assertIn("VAL_INCOMPLETE_BUILD", ctx.exception.error_codes)

                # Approval gate: refusing to approve a QC-failed artifact without override_reason
                sample_art_id = master_res["delivery_artifact_ids"][0]
                with svc.db.transaction():
                    svc.db.execute(
                        "UPDATE artifact SET qc_status = ? WHERE id = ?",
                        (QCStatus.FAILED.value, sample_art_id),
                    )
                with self.assertRaises(RemakerError):
                    svc.approve_artifact(sample_art_id, "e2e-tester")
                # Restore passed status so all 50 approve cleanly
                with svc.db.transaction():
                    svc.db.execute(
                        "UPDATE artifact SET qc_status = ? WHERE id = ?",
                        (QCStatus.PASSED.value, sample_art_id),
                    )

                app_res = svc.approve_passing_artifacts("e2e-tester")
                self.assertEqual(app_res["approved_count"], 50)

                # Pure build & strict validation
                export_info = svc.build_export(adapter_id="classic_era_voiceover")
                self.assertEqual(export_info["exported_count"], 50)
                self.assertEqual(export_info["missing_count"], 0)
                self.assertEqual(export_info["build_completeness"], "complete")
                self.assertEqual(export_info["validation_status"], "passed")

                staging_dir = Path(export_info["staging_dir"])
                quest_mp3s = list((staging_dir / "generated/sounds/quests").glob("*.mp3"))
                gossip_mp3s = list((staging_dir / "generated/sounds/gossip").glob("*.mp3"))
                self.assertEqual(len(quest_mp3s), 45)
                self.assertEqual(len(gossip_mp3s), 5)

                # Golden fixture comparisons
                expected_toc = (GOLDEN_DIR / "AI_VoiceOverData_Classic.toc").read_text(
                    encoding="utf-8"
                )
                actual_toc = (staging_dir / "AI_VoiceOverData_Classic.toc").read_text(
                    encoding="utf-8"
                )
                self.assertEqual(actual_toc, expected_toc)
                self.assertEqual(
                    (staging_dir / "Module.lua").read_text(encoding="utf-8"),
                    (GOLDEN_DIR / "Module.lua").read_text(encoding="utf-8"),
                )

                expected_lookup = (GOLDEN_DIR / "lookup-data.lua").read_text(encoding="utf-8")
                actual_lookup = (staging_dir / "generated/lookup-data.lua").read_text(
                    encoding="utf-8"
                )
                self.assertEqual(actual_lookup, expected_lookup)

                expected_lengths = parse_lua_assignments(
                    (GOLDEN_DIR / "sound-length-data.lua").read_text(encoding="utf-8")
                )["AI_VoiceOverData_Classic_SoundLengths"]
                actual_lengths = parse_lua_assignments(
                    (staging_dir / "generated/sound-length-data.lua").read_text(encoding="utf-8")
                )["AI_VoiceOverData_Classic_SoundLengths"]
                self.assertEqual(set(actual_lengths.keys()), set(expected_lengths.keys()))
                for sid, exp_dur in expected_lengths.items():
                    self.assertAlmostEqual(
                        float(actual_lengths[sid]),
                        float(exp_dur),
                        delta=0.05,
                        msg=f"Duration drift > 0.05s for {sid}",
                    )

                # Manifest schema & provenance verification
                schema = json.loads(
                    (GOLDEN_DIR / "manifest.schema.json").read_text(encoding="utf-8")
                )
                manifest = json.loads(
                    (staging_dir / "generated/manifest.json").read_text(encoding="utf-8")
                )
                for req_field in schema["required"]:
                    self.assertIn(
                        req_field,
                        manifest,
                        f"Manifest missing required field {req_field}",
                    )
                self.assertTrue(manifest["ai_generated"])
                self.assertEqual(manifest["schema_version"], "1.0")
                self.assertEqual(manifest["build_completeness"], "complete")
                self.assertEqual(manifest["missing_count"], 0)

                disclosure_codes = {d["code"] for d in manifest["disclosures"]}
                self.assertIn(AI_GENERATED_DISCLOSURE_CODE, disclosure_codes)
                self.assertIn("synthetic_test_audio", disclosure_codes)
                self.assertEqual(len(manifest["models"]), 1)
                self.assertEqual(manifest["models"][0]["provider_id"], "synthetic-tts-local")
                self.assertEqual(len(manifest["corpus_snapshots"]), 1)
                self.assertGreaterEqual(len(manifest["voice_profiles"]), 1)

                # Verify every file hash in manifest matches staged bytes
                self.assertEqual(len(manifest["files"]), 54)  # .toc + 3 lua + 50 mp3
                for rel_path, meta in manifest["files"].items():
                    file_on_disk = staging_dir / rel_path
                    self.assertTrue(file_on_disk.is_file())
                    self.assertEqual(sha256_file(file_on_disk), meta["sha256"])

                # Deterministic ZIP packaging & safe extraction verification
                out_zip = tmp / "exports" / "AI_VoiceOverData_Classic.zip"
                packaged = svc.package_export(export_info["build_id"], out_zip)
                self.assertTrue(packaged.is_file())
                extract_dest = tmp / "unzipped"
                extracted = extract_zip_safely(packaged, extract_dest)
                self.assertEqual(len(extracted), 55)  # 54 files + manifest.json
                extracted_toc = (
                    extract_dest
                    / "AI_VoiceOverData_Classic"
                    / "AI_VoiceOverData_Classic.toc"
                )
                self.assertTrue(extracted_toc.is_file())

                exports_list = svc.list_exports()
                self.assertEqual(len(exports_list), 1)
                self.assertEqual(exports_list[0]["zip_path"], str(packaged))

    def test_two_quests_with_the_same_line_both_export(self) -> None:
        with temp_dir("wvr_repeated_") as tmp:
            sample = _write_csv_slice(tmp / "two.csv", 1)
            _, row = sample.read_text("utf-8").splitlines()
            with sample.open("a", encoding="utf-8") as file:
                file.write(row.replace("accept,9101,", "accept,9102,") + "\n")
            with StudioService.init_project(tmp / "project") as svc:
                svc.apply_corpus(
                    "voiceover_csv", sample, source_name="two",
                    upstream_revision="v1", license_notes="Original test fixture",
                )
                svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
                svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
                svc.assign_voices()
                self.assertEqual(svc.build_render_queue().created, 2)
                run = svc.run_render_queue_subprocess(max_workers=2)
                self.assertEqual((run.succeeded, run.cache_hits), (1, 1))
                self.assertEqual(svc.master_succeeded_jobs()["mastered_count"], 2)
                self.assertEqual(svc.run_qc()["passed"], 2)
                svc.approve_passing_artifacts("tester")
                stage = Path(svc.build_export()["staging_dir"])
                meta = json.loads((stage / "generated/manifest.json").read_text("utf-8"))
                self.assertEqual(meta["coverage"]["exported_count"], 2)
                self.assertEqual(len(list(stage.rglob("*.mp3"))), 2)

    def test_legacy_quest_without_title_is_missing_from_explicit_partial_build(self) -> None:
        with temp_dir("wvr_legacy_") as tmp, StudioService.init_project(
            tmp / "project", game_flavor="legacy_1_12_1",
        ) as svc:
            sample = tmp / "legacy.csv"
            sample.write_text(
                "source,quest,title,text,name,type,id\n"
                "accept,135,,Follow me.,Guide,creature,7\n"
                "gossip,,,Greetings.,Guide,creature,7\n",
                encoding="utf-8",
            )
            svc.apply_corpus("voiceover_csv", sample)
            svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
            svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
            svc.assign_voices()
            svc.build_render_queue()
            self.assertEqual(svc.run_render_queue().succeeded, 2)
            self.assertEqual(svc.master_succeeded_jobs()["mastered_count"], 2)
            self.assertEqual(svc.run_qc()["failed"], 0)
            svc.approve_passing_artifacts("tester")
            with self.assertRaisesRegex(ExportValidationError, "title"):
                svc.build_export()
            result = svc.build_export(allow_partial=True)
            self.assertEqual(result["missing_count"], 1)
            self.assertEqual(result["exported_count"], 1)
            stage = Path(result["staging_dir"])
            self.assertEqual(len(list((stage / "generated/sounds/gossip").glob("*.mp3"))), 1)

    def test_each_client_exports_its_own_mastering_preset_and_toc(self) -> None:
        for spec in list_export_adapters():
            with self.subTest(adapter=spec.adapter_id), temp_dir("wvr_client_") as tmp:
                sample = tmp / "one.csv"
                sample.write_text(
                    "source,quest,title,text,name,type,id\n"
                    "accept,135,A message,Follow me.,Guide,creature,7\n", encoding="utf-8"
                )
                with StudioService.init_project(
                    tmp / "project", name="Client export", game_flavor=spec.game_flavor,
                ) as svc:
                    svc.apply_corpus(
                        "voiceover_csv", sample, source_name="one",
                        upstream_revision="v1", license_notes="Original test fixture",
                    )
                    svc.prepare_text(auto_approve_deterministic=True, reviewed_by="tester")
                    svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
                    svc.assign_voices()
                    self.assertEqual(svc.build_render_queue().created, 1)
                    self.assertEqual(svc.run_render_queue().succeeded, 1)
                    self.assertEqual(svc.master_succeeded_jobs()["mastered_count"], 1)
                    self.assertEqual(svc.run_qc()["failed"], 0)
                    svc.approve_passing_artifacts("tester")
                    build = svc.build_export()
                    stage = Path(build["staging_dir"])
                    toc = (stage / spec.toc_filename).read_text(encoding="utf-8")
                    self.assertIn("## X-VoiceOver-DataModule-Version: 1", toc)
                    self.assertIn("## RequiredDeps: AI_VoiceOver", toc)
                    self.assertIn("## LoadOnDemand: 1", toc)
                    self.assertEqual(toc.strip().splitlines()[-1], "Module.lua")
                    module = (stage / "Module.lua").read_text(encoding="utf-8")
                    self.assertIn(f'DataModules:Register("{spec.module_name}"', module)
                    meta = json.loads((stage / "generated/manifest.json").read_text("utf-8"))
                    self.assertEqual(meta["mastering_preset_id"], spec.required_preset_id)
                    self.assertEqual(meta["module_name"], spec.module_name)
                    self.assertEqual(meta["coverage"]["exported_count"], 1)

    def test_legacy_adapters_are_isolated(self) -> None:
        specs = {s.adapter_id: s for s in list_export_adapters()}
        self.assertEqual(
            set(specs.keys()),
            {
                "classic_era_voiceover",
                "tbc_anniversary_voiceover",
                "forever_voiceover",
                "legacy_1_12_1",
                "legacy_2_4_3",
            },
        )
        self.assertFalse(specs["classic_era_voiceover"].legacy_mode)
        self.assertEqual(specs["classic_era_voiceover"].interface_version, "11509")
        self.assertEqual(specs["tbc_anniversary_voiceover"].interface_version, "20506")
        self.assertFalse(specs["forever_voiceover"].legacy_mode)
        self.assertEqual(specs["forever_voiceover"].interface_version, "16001")
        self.assertTrue(specs["legacy_1_12_1"].legacy_mode)
        self.assertEqual(specs["legacy_1_12_1"].interface_version, "11200")
        self.assertEqual(specs["legacy_1_12_1"].required_preset_id, "legacy_112_mp3_cbr")
        self.assertTrue(specs["legacy_2_4_3"].legacy_mode)
        self.assertEqual(specs["legacy_2_4_3"].interface_version, "20400")
        self.assertEqual(specs["legacy_2_4_3"].required_preset_id, "legacy_243_mp3_cbr")
        self.assertNotEqual(
            type(get_export_adapter("classic_era_voiceover")),
            type(get_export_adapter("legacy_1_12_1")),
        )

    def test_bakeoff_runner_smoke(self) -> None:
        """BakeoffRunner produces metrics, blind HTML/JSON packets, and unblinding key."""
        with temp_dir("wvr_bakeoff_smoke_") as tmp:
            with StudioService.init_project(tmp / "proj", name="Bakeoff Smoke") as svc:
                engines = {
                    "engine-alpha-secret": SyntheticTTSProvider(
                        provider_id="engine-alpha-secret",
                        model_revision="rev-alpha",
                        sample_rate_hz=44100,
                    ),
                    "engine-beta-secret": SyntheticTTSProvider(
                        provider_id="engine-beta-secret",
                        model_revision="rev-beta",
                        sample_rate_hz=24000,
                    ),
                }
                report = svc.run_bakeoff(
                    engines=engines,
                    seeds=(101, 202, 303),
                    asr_provider=MockASRProvider(default_mode="exact"),
                    item_ids=("eval_qexc_01",),
                    output_dir=tmp / "bakeoff_out",
                )

                self.assertEqual(report.item_count, 1)
                self.assertEqual(len(report.seeds), 3)
                self.assertEqual(len(report.samples), 6)  # 2 engines * 1 item * 3 seeds
                self.assertEqual(len(report.engine_summaries), 2)

                for summary in report.engine_summaries:
                    self.assertEqual(summary.total_runs, 3)
                    self.assertEqual(summary.succeeded_runs, 3)
                    self.assertEqual(summary.failure_rate, 0.0)
                    self.assertEqual(summary.mean_wer, 0.0)
                    self.assertEqual(summary.mean_cer, 0.0)
                    self.assertEqual(summary.watchlist_hit_rate, 1.0)
                    self.assertIsNotNone(summary.mean_lufs)

                # Strict blindness check: engine names must NOT appear in blind packet HTML or JSON
                blind_html = report.blind_html_path.read_text(encoding="utf-8")
                blind_json_text = report.blind_json_path.read_text(encoding="utf-8")
                for secret_name in (
                    "engine-alpha-secret",
                    "engine-beta-secret",
                    "rev-alpha",
                    "rev-beta",
                ):
                    self.assertNotIn(secret_name, blind_html)
                    self.assertNotIn(secret_name, blind_json_text)

                unblind = json.loads(report.unblinding_key_path.read_text(encoding="utf-8"))
                self.assertEqual(len(unblind["samples"]), 6)
                mapped_engines = {s["engine_id"] for s in unblind["samples"].values()}
                self.assertEqual(mapped_engines, {"engine-alpha-secret", "engine-beta-secret"})

    def test_cli_full_pipeline_wiring(self) -> None:
        """Full CLI command flow from init-db through export build, validate, and package."""
        with temp_dir("wvr_cli_e2e_") as tmp:
            proj = tmp / "cli_proj"
            mini_csv = _write_csv_slice(tmp / "mini_3.csv", 3)

            def _run_json(argv: list[str]) -> dict:
                code, out, err = run_cli_capture([*argv, "--json"])
                self.assertEqual(code, 0, msg=f"CLI failed for {argv}: {err}")
                return json.loads(out)

            _run_json(["init-db", "--project", str(proj), "--name", "CLI Smoke"])
            insp = _run_json(
                [
                    "corpus", "inspect", "--project", str(proj),
                    "--adapter", "voiceover_csv", "--path", str(mini_csv),
                ]
            )
            self.assertEqual(insp["utterance_total"], 3)

            _run_json(
                [
                    "corpus", "apply", "--project", str(proj),
                    "--adapter", "voiceover_csv", "--path", str(mini_csv),
                    "--revision", "cli-r1", "--license", "Original synthetic test data",
                ]
            )
            cov = _run_json(["corpus", "coverage", "--project", str(proj)])
            self.assertEqual(cov["total_utterances"], 3)

            _run_json(
                [
                    "pronunciation", "import", "--project", str(proj),
                    str(recipe_path("sample_pronunciations.json")),
                ]
            )
            pl = _run_json(["pronunciation", "list", "--project", str(proj)])
            self.assertGreater(pl["count"], 0)

            _run_json(
                ["text", "prepare", "--project", str(proj), "--auto-approve", "--reviewer", "cli"]
            )
            _run_json(
                ["voices", "seed-archetypes", "--project", str(proj), "--auto-approve"]
            )
            _run_json(["voices", "assign", "--project", str(proj)])
            exp_voice = _run_json(
                [
                    "voices", "explain", "--project", str(proj),
                    "--speaker", "classic_era:creature:1001",
                ]
            )
            self.assertEqual(exp_voice["speaker_key"], "classic_era:creature:1001")

            qb = _run_json(["queue", "build", "--project", str(proj)])
            self.assertEqual(qb["created"], 3)
            qr = _run_json(
                ["queue", "run", "--project", str(proj), "--workers", "2"]
            )
            self.assertEqual(qr["succeeded"], 3)
            qs = _run_json(["queue", "status", "--project", str(proj)])
            self.assertEqual(qs["counts_by_state"]["succeeded"], 3)

            mr = _run_json(["audio", "master", "--project", str(proj), "--workers", "2"])
            self.assertEqual(mr["mastered_count"], 3)

            qcr = _run_json(
                ["qc", "run", "--project", str(proj), "--asr-provider", "mock", "--workers", "2"]
            )
            self.assertEqual(qcr["evaluated"], 3)
            self.assertEqual(qcr["failed"], 0)

            ap = _run_json(
                ["qc", "approve-passing", "--project", str(proj), "--reviewer", "cli"]
            )
            self.assertEqual(ap["approved_count"], 3)

            eb = _run_json(
                ["export", "build", "--project", str(proj), "--adapter", "classic_era_voiceover"]
            )
            self.assertEqual(eb["exported_count"], 3)

            ev = _run_json(["export", "validate", "--staging", eb["staging_dir"]])
            self.assertTrue(ev["passed"])

            out_zip = tmp / "cli_export.zip"
            ep = _run_json(
                [
                    "export", "package", "--project", str(proj),
                    "--build-id", eb["build_id"], "--out", str(out_zip),
                ]
            )
            self.assertTrue(Path(ep["zip_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
