"""Unit tests for cross-source conflict preservation/resolution, display-model map, and coverage."""

from __future__ import annotations

import json
import unittest

from tests.helpers import fixture_path, temp_workspace
from wow_voice_remaker.corpus import (
    CorpusImportEngine,
    CorpusImportError,
    ImportSourceMeta,
    apply_source_priority,
    detect_unsupported_dynamic_variables,
    generate_coverage_report,
    get_effective_utterance_text,
    import_display_model_map,
    list_conflicts,
    resolve_conflict,
    resolve_npc_race_sex_from_display_models,
)
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import GameFlavor, ProjectConfig, sha256_text, utc_now_iso
from wow_voice_remaker.storage.artifact_store import ArtifactStore


class TestReconciliationAndCoverage(unittest.TestCase):
    def _import_full_vertical_slice(
        self,
        db: ProjectDatabase,
        project_id: str,
        store: ArtifactStore,
    ) -> dict[str, str]:
        engine = CorpusImportEngine(db, project_id, artifact_store=store)

        vo = engine.apply(
            "voiceover_csv",
            fixture_path("vertical_slice", "voiceover_sample.csv"),
            ImportSourceMeta(
                adapter_id="voiceover_csv",
                source_name="voiceover_vertical_slice",
                upstream_revision="vo-synth-v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic VoiceOver vertical slice",
            ),
            source_id="src-voiceover",
        )
        cm = engine.apply(
            "cmangos_extract",
            fixture_path("vertical_slice", "cmangos_extract_sample.json"),
            ImportSourceMeta(
                adapter_id="cmangos_extract",
                source_name="cmangos_vertical_slice",
                upstream_revision="cm-synth-v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic CMaNGOS-shaped extract",
            ),
            source_id="src-cmangos",
        )
        qs = engine.apply(
            "questie_lua",
            fixture_path("vertical_slice", "questie_supplement_sample.lua"),
            ImportSourceMeta(
                adapter_id="questie_lua",
                source_name="questie_vertical_slice",
                upstream_revision="qs-synth-v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic Questie-shaped Lua supplement",
            ),
            source_id="src-questie",
        )
        sv = engine.apply(
            "savedvariables_lua",
            fixture_path("vertical_slice", "savedvariables_sample.lua"),
            ImportSourceMeta(
                adapter_id="savedvariables_lua",
                source_name="savedvariables_vertical_slice",
                upstream_revision="sv-synth-v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic SavedVariables discovery capture",
            ),
            source_id="src-savedvars",
        )
        return {
            "voiceover": vo.source_id,
            "cmangos": cm.source_id,
            "questie": qs.source_id,
            "savedvars": sv.source_id,
        }

    def test_cross_source_conflict_preservation_and_explicit_resolution(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-rec", name="Reconciliation Slice")
            db.ensure_project(cfg, paths.root)
            store = ArtifactStore(paths.data_dir)
            engine = CorpusImportEngine(db, cfg.project_id, artifact_store=store)

            # Step 1: Import VoiceOver CSV baseline
            vo_rep = engine.apply(
                "voiceover_csv",
                fixture_path("vertical_slice", "voiceover_sample.csv"),
                ImportSourceMeta(
                    adapter_id="voiceover_csv",
                    source_name="voiceover_vertical_slice",
                    upstream_revision="vo-synth-v1",
                    game_flavor=GameFlavor.CLASSIC_ERA,
                    locale="enUS",
                    license_notes="Original synthetic VoiceOver vertical slice",
                ),
                source_id="src-vo",
            )
            self.assertEqual(vo_rep.conflicts_recorded, 0)

            # Step 2: Inspect CMaNGOS extract -> detects exact 2 intentional conflicts with 0 writes
            cm_meta = ImportSourceMeta(
                adapter_id="cmangos_extract",
                source_name="cmangos_vertical_slice",
                upstream_revision="cm-synth-v1",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                license_notes="Original synthetic CMaNGOS extract",
            )
            cm_path = fixture_path("vertical_slice", "cmangos_extract_sample.json")
            cm_inspect = engine.inspect("cmangos_extract", cm_path, cm_meta)
            self.assertEqual(len(cm_inspect.conflicts), 2)
            self.assertEqual(cm_inspect.utterance_duplicates_in_db, 1)  # Quest 9102 accept
            self.assertEqual(cm_inspect.npc_enriched, 2)  # NPCs 1001 & 1007 gain rank/zones
            self.assertEqual(list_conflicts(db, cfg.project_id), [])

            # Apply CMaNGOS -> records both conflicts without overwriting baseline values
            cm_apply = engine.apply("cmangos_extract", cm_path, cm_meta, source_id="src-cm")
            self.assertEqual(cm_apply.conflicts_recorded, 2)
            self.assertEqual(cm_apply.utterances_deduplicated, 1)
            self.assertEqual(cm_apply.npcs_enriched, 2)

            # Verify NPC 1001 was NOT overwritten on subname, but WAS enriched on rank & zones
            npc_1001 = db.fetchone(
                "SELECT id, subname, rank, zones_json FROM npc WHERE entity_id = 1001"
            )
            assert npc_1001 is not None
            self.assertEqual(npc_1001["subname"], "Osthaven Garrison")
            self.assertEqual(npc_1001["rank"], "commander")
            self.assertEqual(json.loads(npc_1001["zones_json"]), ["Kaelthar", "Osthaven"])

            # Verify Utterance quest:9101 accept was NOT overwritten
            utt_9101 = db.fetchone(
                """
                SELECT id, source_text FROM utterance
                WHERE source_identifier = 'quest:9101' AND content_type = 'accept'
                """
            )
            assert utt_9101 is not None
            original_9101_text = str(utt_9101["source_text"])
            self.assertTrue(original_9101_text.startswith("Well met, $N!"))

            # Inspect open conflicts
            open_conflicts = list_conflicts(db, cfg.project_id, status="open")
            self.assertEqual(len(open_conflicts), 2)
            by_kind = {c.entity_kind: c for c in open_conflicts}
            npc_conflict = by_kind["npc"]
            utt_conflict = by_kind["utterance"]

            self.assertEqual(npc_conflict.field_name, "subname")
            self.assertEqual(npc_conflict.existing_value, "Osthaven Garrison")
            self.assertEqual(npc_conflict.incoming_value, "Lord Commander of Osthaven")
            self.assertEqual(utt_conflict.field_name, "source_text")
            self.assertTrue(str(utt_conflict.incoming_value).startswith("Stand ready, $N!"))

            # Resolve NPC conflict in favor of CMaNGOS (incoming)
            resolved_npc = resolve_conflict(
                db,
                npc_conflict.id,
                "src-cm",
                "reviewer_alice",
                resolution_note="CMaNGOS title preferred",
            )
            self.assertEqual(resolved_npc.status, "resolved")
            self.assertEqual(resolved_npc.winning_source_id, "src-cm")
            self.assertEqual(resolved_npc.resolved_value, "Lord Commander of Osthaven")
            npc_1001_after = db.fetchone(
                "SELECT subname, factual_meta_json FROM npc WHERE entity_id = 1001"
            )
            assert npc_1001_after is not None
            self.assertEqual(npc_1001_after["subname"], "Lord Commander of Osthaven")
            meta_1001 = json.loads(npc_1001_after["factual_meta_json"])
            self.assertEqual(
                meta_1001["conflict_resolutions"]["subname"]["winning_source_id"], "src-cm"
            )

            # Resolving already-resolved conflict raises CorpusImportError
            with self.assertRaises(CorpusImportError):
                resolve_conflict(db, npc_conflict.id, "src-vo", "reviewer_alice")

            # Resolve Utterance source_text conflict in favor of CMaNGOS (incoming):
            # utterance.source_text remains immutable in SQLite, while effective text updates!
            resolved_utt = resolve_conflict(
                db,
                utt_conflict.id,
                "src-cm",
                "reviewer_alice",
                resolution_note="Use CMaNGOS canonical quest text",
            )
            self.assertEqual(resolved_utt.status, "resolved")
            utt_9101_after = db.fetchone(
                "SELECT source_text FROM utterance WHERE id = ?", (utt_9101["id"],)
            )
            assert utt_9101_after is not None
            self.assertEqual(utt_9101_after["source_text"], original_9101_text)
            self.assertEqual(
                get_effective_utterance_text(db, str(utt_9101["id"])),
                utt_conflict.incoming_value,
            )

            # Step 3: Apply Questie Lua supplement -> conflicts on 1004 (subname & display_ids)
            # and 1013 (display_ids)
            qs_apply = engine.apply(
                "questie_lua",
                fixture_path("vertical_slice", "questie_supplement_sample.lua"),
                ImportSourceMeta(
                    adapter_id="questie_lua",
                    source_name="questie_vertical_slice",
                    upstream_revision="qs-synth-v1",
                    game_flavor=GameFlavor.CLASSIC_ERA,
                    locale="enUS",
                    license_notes="Original synthetic Questie supplement",
                ),
                source_id="src-qs",
            )
            self.assertEqual(qs_apply.npcs_inserted, 1)  # NPC 1023 Warden Merrick Oakshield
            # Conflicts: 1004 subname, 1004 display_id, 1013 display_id
            self.assertEqual(qs_apply.conflicts_recorded, 3)

            # Batch priority resolution: prefer Questie over VoiceOver for entity corrections
            batch_resolved = apply_source_priority(
                db,
                cfg.project_id,
                source_priority=["src-qs", "src-vo"],
                resolved_by="priority_bot",
            )
            self.assertEqual(len(batch_resolved), 3)
            self.assertEqual(list_conflicts(db, cfg.project_id, status="open"), [])

            npc_1013 = db.fetchone("SELECT display_ids_json FROM npc WHERE entity_id = 1013")
            assert npc_1013 is not None
            self.assertEqual(json.loads(npc_1013["display_ids_json"]), [30113])

    def test_versioned_display_model_map_import_and_resolution(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-dmm", name="Display Map Test")
            db.ensure_project(cfg, paths.root)
            store = ArtifactStore(paths.data_dir)
            self._import_full_vertical_slice(db, cfg.project_id, store)

            # Before display_model_map resolution: NPC 1019 and 1024 have display_ids
            # but NULL race/sex
            npc_1019_before = db.fetchone("SELECT race, sex FROM npc WHERE entity_id = 1019")
            npc_1024_before = db.fetchone("SELECT race, sex FROM npc WHERE entity_id = 1024")
            npc_1001_before = db.fetchone("SELECT race, sex FROM npc WHERE entity_id = 1001")
            assert npc_1019_before and npc_1024_before and npc_1001_before
            self.assertIsNone(npc_1019_before["race"])
            self.assertIsNone(npc_1019_before["sex"])
            self.assertIsNone(npc_1024_before["race"])
            self.assertIsNone(npc_1024_before["sex"])
            self.assertEqual((npc_1001_before["race"], npc_1001_before["sex"]), ("human", "male"))

            map_path = fixture_path("vertical_slice", "display_model_map.json")
            imp = import_display_model_map(db, cfg.project_id, map_path)
            self.assertEqual(imp.map_version, "classic_era_synthetic_v1")
            self.assertEqual(imp.game_flavor, "classic_era")
            self.assertEqual(imp.inserted, 25)
            self.assertEqual(imp.updated, 0)

            # Re-importing same version updates idempotently without duplicating rows
            imp2 = import_display_model_map(db, cfg.project_id, map_path)
            self.assertEqual(imp2.inserted, 0)
            self.assertEqual(imp2.updated, 25)

            res = resolve_npc_race_sex_from_display_models(
                db,
                cfg.project_id,
                game_flavor=GameFlavor.CLASSIC_ERA,
                map_version="classic_era_synthetic_v1",
            )
            self.assertEqual(res.npcs_checked, 2)
            self.assertEqual(res.npcs_resolved, 2)
            self.assertEqual(res.npcs_unresolved, 0)

            npc_1019_after = db.fetchone(
                "SELECT race, sex, factual_meta_json FROM npc WHERE entity_id = 1019"
            )
            npc_1024_after = db.fetchone(
                "SELECT race, sex, factual_meta_json FROM npc WHERE entity_id = 1024"
            )
            npc_1020_after = db.fetchone("SELECT race, sex FROM npc WHERE entity_id = 1020")
            assert npc_1019_after and npc_1024_after and npc_1020_after

            self.assertEqual((npc_1019_after["race"], npc_1019_after["sex"]), ("dwarf", "female"))
            self.assertEqual((npc_1024_after["race"], npc_1024_after["sex"]), ("human", "male"))
            # Chronicle Narrator (1020) has no display_id, so race/sex remains NULL
            # (narrator fallback)
            self.assertIsNone(npc_1020_after["race"])
            self.assertIsNone(npc_1020_after["sex"])

            meta_1019 = json.loads(npc_1019_after["factual_meta_json"])
            self.assertEqual(
                meta_1019["display_model_resolution"]["map_version"],
                "classic_era_synthetic_v1",
            )
            self.assertEqual(meta_1019["display_model_resolution"]["display_id"], 30019)

            # Verify version-pinned display map does not overwrite existing factual race/sex
            v2_map = paths.root / "display_model_map_v2.json"
            v2_map.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "game_flavor": "classic_era",
                        "map_version": "classic_era_synthetic_v2",
                        "models": [
                            {"display_id": 30001, "race": "orc", "sex": "female"},
                            {"display_id": 39999, "race": "gnome", "sex": "female"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imp_v2 = import_display_model_map(db, cfg.project_id, v2_map)
            self.assertEqual(imp_v2.map_version, "classic_era_synthetic_v2")
            self.assertEqual(imp_v2.inserted, 2)

            res_v2 = resolve_npc_race_sex_from_display_models(
                db,
                cfg.project_id,
                game_flavor=GameFlavor.CLASSIC_ERA,
                map_version="classic_era_synthetic_v2",
            )
            self.assertEqual(res_v2.npcs_resolved, 0)
            npc_1001_still = db.fetchone("SELECT race, sex FROM npc WHERE entity_id = 1001")
            assert npc_1001_still is not None
            self.assertEqual((npc_1001_still["race"], npc_1001_still["sex"]), ("human", "male"))

    def test_retroactive_npc_linking_when_utterance_arrives_before_npc(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-link", name="Retroactive Link Test")
            db.ensure_project(cfg, paths.root)
            engine = CorpusImportEngine(db, cfg.project_id)

            # Import an utterance-only SavedVariables capture for entity 2050 first
            sv_only = paths.root / "utt_first.lua"
            sv_only.write_text(
                """
                VoiceOverDiscoveryDB = {
                    meta = {
                        gameFlavor = "classic_era",
                        locale = "enUS",
                        clientVersion = "1.15.6",
                        clientBuild = "58185",
                    },
                    utterances = {
                        [1] = {
                            contentType = "gossip",
                            sourceIdentifier = "gossip:retro_1",
                            entityType = "creature",
                            entityId = 2050,
                            text = "The northern beacon shines clear tonight.",
                        },
                    },
                }
                """,
                encoding="utf-8",
            )
            engine.apply(
                "savedvariables_lua",
                sv_only,
                ImportSourceMeta(
                    adapter_id="savedvariables_lua",
                    source_name="sv_utt_first",
                    upstream_revision="v1",
                    game_flavor=GameFlavor.CLASSIC_ERA,
                    locale="enUS",
                    license_notes="Synthetic test",
                ),
            )
            utt_before = db.fetchone(
                "SELECT id, npc_id FROM utterance WHERE source_identifier = 'gossip:retro_1'"
            )
            assert utt_before is not None
            self.assertIsNone(utt_before["npc_id"])

            # Now import NPC 2050 via Questie supplement -> utterance.npc_id links automatically
            q_npc = paths.root / "npc_later.lua"
            q_npc.write_text(
                """
                QuestieSupplementDB = {
                    npcCorrections = {
                        [2050] = {
                            name = "Lantern Keeper Dorin",
                            entity_type = "creature",
                            race = "human",
                            sex = "male",
                        },
                    },
                }
                """,
                encoding="utf-8",
            )
            engine.apply(
                "questie_lua",
                q_npc,
                ImportSourceMeta(
                    adapter_id="questie_lua",
                    source_name="q_npc_later",
                    upstream_revision="v1",
                    game_flavor=GameFlavor.CLASSIC_ERA,
                    locale="enUS",
                    license_notes="Synthetic test",
                ),
            )
            utt_after = db.fetchone(
                "SELECT npc_id FROM utterance WHERE id = ?", (utt_before["id"],)
            )
            npc_row = db.fetchone("SELECT id FROM npc WHERE entity_id = 2050")
            assert utt_after is not None and npc_row is not None
            self.assertEqual(utt_after["npc_id"], npc_row["id"])

    def test_unsupported_dynamic_variable_detection(self) -> None:
        self.assertEqual(
            detect_unsupported_dynamic_variables(
                "|Hitem:$Z|h[Bridge]|h |Ticon:$P|t $Gthe %s:the {name}; %1$c $Z $Z"
            ),
            ["%s", "{name}", "%1$c", "$Z", "$Z"],
        )
        self.assertEqual(
            detect_unsupported_dynamic_variables(
                "Hail $N! As a $C of $R blood, $Gbrother:sister;,$B take $10 gold."
            ),
            [],
        )
        self.assertEqual(
            detect_unsupported_dynamic_variables("Check $Z code and $P marker plus $Gbroken"),
            ["$Z", "$P", "$G_malformed"],
        )

    def test_full_coverage_report_fields_and_scope_filtering(self) -> None:
        with temp_workspace() as paths, ProjectDatabase(paths.db_path) as db:
            db.migrate()
            cfg = ProjectConfig(project_id="proj-cov", name="Coverage Report Test")
            db.ensure_project(cfg, paths.root)
            store = ArtifactStore(paths.data_dir)
            self._import_full_vertical_slice(db, cfg.project_id, store)

            now = utc_now_iso()
            # Seed a voice profile + assignments for exact_npc, archetype, and race_sex_baseline
            with db.transaction():
                db.execute(
                    """
                    INSERT INTO voice_profile (
                        id, project_id, slug, version, display_name, description,
                        archetype_id, creation_method, rights_status, consent_notes,
                        provider_id, model_revision, supported_languages_json,
                        profile_revision_hash, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "vp-1",
                        cfg.project_id,
                        "highland-commander",
                        1,
                        "Highland Commander",
                        "Original synthetic commander voice",
                        "highland_commander",
                        "voice_design",
                        "approved_original",
                        "Synthetic original voice design",
                        "synthetic-tts-local",
                        "stdlib-v1",
                        '["enUS"]',
                        sha256_text("vp-1"),
                        "approved",
                        now,
                    ),
                )
                # Assign exact_npc for 1001, archetype for scholar_archivist, race_sex for orc:male
                db.execute(
                    """
                    INSERT INTO voice_assignment (
                        id, project_id, scope_type, scope_key, voice_profile_id,
                        priority, active, assigned_at
                    ) VALUES
                        ('va-1', ?, 'exact_npc', 'classic_era:creature:1001', 'vp-1', 10, 1, ?),
                        ('va-2', ?, 'archetype', 'scholar_archivist', 'vp-1', 30, 1, ?),
                        ('va-3', ?, 'race_sex_baseline', 'orc:male', 'vp-1', 40, 1, ?)
                    """,
                    (cfg.project_id, now, cfg.project_id, now, cfg.project_id, now),
                )

                # Seed revisions, artifacts, and render jobs for 5 utterances
                sample_utts = db.fetchall(
                    "SELECT id, source_text FROM utterance ORDER BY id ASC LIMIT 5"
                )
                self.assertEqual(len(sample_utts), 5)

                rev_specs = [
                    ("rev-1", sample_utts[0]["id"], "approved", "resolved_neutral"),
                    ("rev-2", sample_utts[1]["id"], "approved", "none"),
                    ("rev-3", sample_utts[2]["id"], "approved", "none"),
                    ("rev-4", sample_utts[3]["id"], "draft", "excluded_dynamic"),
                    ("rev-5", sample_utts[4]["id"], "needs_review", "none"),
                ]
                for rev_id, utt_id, app_status, dyn_status in rev_specs:
                    db.execute(
                        """
                        INSERT INTO utterance_revision (
                            id, utterance_id, revision_number, spoken_text,
                            spoken_text_sha256, ruleset_version, delivery_plan_json,
                            transformation_log_json, dynamic_var_status,
                            approval_status, created_at
                        ) VALUES (?, ?, 1, ?, ?, 'rules-v1', '{}', '[]', ?, ?, ?)
                        """,
                        (
                            rev_id,
                            utt_id,
                            "Normalized line.",
                            sha256_text("Normalized line."),
                            dyn_status,
                            app_status,
                            now,
                        ),
                    )

                db.execute(
                    """
                    INSERT INTO artifact (
                        id, project_id, kind, rel_path, sha256, byte_size, format,
                        qc_status, approval_status, created_at
                    ) VALUES (
                        ?, ?, 'delivery', 'delivery/aa/a.mp3', ?, 1024, 'mp3',
                        'passed', 'approved', ?
                    )
                    """,
                    ("art-1", cfg.project_id, sha256_text("mp3"), now),
                )

                job_specs = [
                    ("job-1", "rev-1", "approved", "art-1"),
                    ("job-2", "rev-2", "succeeded", None),
                    ("job-3", "rev-3", "failed", None),
                    ("job-4", "rev-4", "pending", None),
                    ("job-5", "rev-5", "cancelled", None),
                ]
                for job_id, rev_id, state, art_id in job_specs:
                    db.execute(
                        """
                        INSERT INTO render_job (
                            id, project_id, utterance_revision_id, voice_profile_id,
                            provider_id, model_revision, generation_params_json,
                            mastering_preset_id, cache_key, state,
                            delivery_artifact_id, created_at, updated_at
                        ) VALUES (
                            ?, ?, ?, 'vp-1', 'synthetic-tts-local', 'stdlib-v1', '{}',
                            'classic_voiceover_mp3_64k', ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            job_id,
                            cfg.project_id,
                            rev_id,
                            sha256_text(job_id),
                            state,
                            art_id,
                            now,
                            now,
                        ),
                    )

            # Resolve one conflict so both open_conflicts and resolved_conflicts are non-zero
            all_open = list_conflicts(db, cfg.project_id, status="open")
            # 2 from cmangos + 3 from questie (savedvars matches vo on 1001)
            self.assertEqual(len(all_open), 5)
            resolve_conflict(db, all_open[0].id, all_open[0].existing_source_id, "qa_lead")

            report = generate_coverage_report(
                db,
                cfg.project_id,
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            )

            self.assertEqual(
                report.snapshot_ids,
                ("src-voiceover", "src-cmangos", "src-questie", "src-savedvars"),
            )
            self.assertEqual(report.snapshot_revisions["src-voiceover"], "vo-synth-v1")
            self.assertEqual(report.total_npcs, 25)  # 20 CSV + 3 CMaNGOS + 1 Questie + 1 SavedVars
            # Utterances: 200 CSV + 6 new CMaNGOS (1 dup + 1 conflict skipped) + 6 SavedVars = 212
            self.assertEqual(report.total_utterances, 212)
            self.assertEqual(
                report.totals_by_content_type,
                {
                    "accept": 62,
                    "complete": 62,
                    "gossip": 24,
                    "item": 1,
                    "object": 1,
                    "progress": 61,
                    "scripted": 1,
                },
            )
            # Every utterance except item:9501 (no item NPC row) has a resolved NPC speaker
            self.assertEqual(report.records_with_resolved_speakers, 211)
            # NPCs without factual race/sex yet:
            # 1019 (10 lines), 1020 (11 lines), 1024 (3 lines) -> 211 - 24 = 187
            self.assertEqual(report.records_with_factual_race_sex, 187)
            # Voice assignments: 1001 (11), scholar_archivist 1004/1005/1006 (30),
            # orc:male 1007/1009 (20) -> 61
            self.assertEqual(report.records_with_voice_assignment, 61)
            self.assertEqual(report.speech_revisions_total, 5)
            self.assertEqual(report.speech_revisions_approved, 3)
            self.assertEqual(report.renders_approved, 1)
            self.assertEqual(report.renders_succeeded, 1)
            self.assertEqual(report.renders_failed, 1)
            self.assertEqual(report.renders_pending, 1)
            self.assertEqual(report.renders_cancelled, 1)
            self.assertEqual(report.renders_running, 0)
            self.assertEqual(report.open_conflicts, 4)
            self.assertEqual(report.resolved_conflicts, 1)
            self.assertEqual(report.conflicts_by_entity_kind, {"npc": 4, "utterance": 1})
            self.assertEqual(report.dynamic_exclusions, 1)
            self.assertEqual(report.unsupported_dynamic_variables, {"$P": 1, "$Z": 1})

            # JSON serialization & human-readable summary
            as_dict = report.to_dict()
            encoded = json.dumps(as_dict)
            self.assertIn("totals_by_content_type", encoded)
            summary = report.format_summary()
            self.assertIn("src-voiceover (vo-synth-v1)", summary)
            self.assertIn("Dynamic exclusions: 1", summary)
            self.assertIn("$Z=1", summary)

            # Filtering to a different flavor/locale returns cleanly zeroed report
            empty_tbc = generate_coverage_report(
                db,
                cfg.project_id,
                game_flavor=GameFlavor.TBC_ANNIVERSARY,
                locale="enUS",
            )
            self.assertEqual(empty_tbc.total_utterances, 0)
            self.assertEqual(empty_tbc.total_npcs, 0)
            self.assertEqual(empty_tbc.open_conflicts, 0)


if __name__ == "__main__":
    unittest.main()
