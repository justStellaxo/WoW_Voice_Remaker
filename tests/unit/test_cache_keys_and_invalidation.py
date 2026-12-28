"""Layer 1 unit tests for canonical render cache keys and selective invalidation."""

from __future__ import annotations

import json
import unittest
from typing import Any

from tests.helpers import temp_workspace
from wow_voice_remaker.config import ProjectPaths
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    AssignmentScope,
    CreationMethod,
    GameFlavor,
    JobState,
    ProfileStatus,
    ProjectConfig,
    canonical_json,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.providers.contracts import SynthesisRequest, SynthesisResult
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.queue import (
    RenderCacheKeyInput,
    RenderQueueManager,
    compute_render_cache_key,
)
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.assignment import AssignmentResolver
from wow_voice_remaker.voices.invalidation import InvalidationPlanner
from wow_voice_remaker.voices.registry import VoiceRegistry


class _CountingSyntheticProvider(SyntheticTTSProvider):
    """SyntheticTTSProvider wrapper that records every synthesis invocation."""

    def __init__(self) -> None:
        super().__init__()
        self.synthesized_job_ids: list[str] = []

    def synthesize(self, request: SynthesisRequest, **kwargs: Any) -> SynthesisResult:
        self.synthesized_job_ids.append(request.job_id)
        return super().synthesize(request, **kwargs)


class TestRenderCacheKey(unittest.TestCase):
    def _base_input(self, **overrides: Any) -> RenderCacheKeyInput:
        params: dict[str, Any] = {
            "game_flavor": GameFlavor.CLASSIC_ERA,
            "locale": "enUS",
            "utterance_revision_hash": sha256_text("Hold the ridge, traveler."),
            "voice_profile_revision_hash": sha256_text("profile-rev-v1"),
            "tts_provider_id": "synthetic-tts-local",
            "tts_model_revision": "synthetic-v1",
            "generation_params": {"seed": 42, "pace": 1.0, "nested": {"b": 2, "a": 1}},
            "mastering_preset_hash": sha256_text("classic_voiceover_mp3_64k:v1"),
        }
        params.update(overrides)
        return RenderCacheKeyInput(**params)

    def test_exact_sha256_and_canonical_json_equivalence(self) -> None:
        inp = self._base_input()
        key = compute_render_cache_key(inp)

        self.assertEqual(len(key), 64)
        self.assertEqual(key, key.lower())
        expected = sha256_text(canonical_json(inp.to_dict()))
        self.assertEqual(key, expected)

        # Enum vs string flavor produce identical hash
        same_str_flavor = self._base_input(game_flavor="classic_era")
        self.assertEqual(compute_render_cache_key(same_str_flavor), key)

        # Different dict key insertion order and tuple vs list produce identical hash
        reordered_params = self._base_input(
            generation_params={"nested": {"a": 1, "b": 2}, "pace": 1.0, "seed": 42}
        )
        self.assertEqual(compute_render_cache_key(reordered_params), key)

        list_inp = self._base_input(generation_params={"tags": ["calm", "low"]})
        tuple_inp = self._base_input(generation_params={"tags": ("calm", "low")})
        self.assertEqual(
            compute_render_cache_key(list_inp),
            compute_render_cache_key(tuple_inp),
        )

        # None vs {} for generation_params produce identical hash
        self.assertEqual(
            compute_render_cache_key(self._base_input(generation_params=None)),
            compute_render_cache_key(self._base_input(generation_params={})),
        )

    def test_mutating_caller_dict_after_construction_does_not_change_key(self) -> None:
        raw_params: dict[str, Any] = {"seed": 7, "nested": {"x": 1}}
        inp = self._base_input(generation_params=raw_params)
        key_before = compute_render_cache_key(inp)

        raw_params["seed"] = 999
        raw_params["nested"]["x"] = 999
        key_after = compute_render_cache_key(inp)
        self.assertEqual(key_before, key_after)

    def test_sensitivity_to_all_eight_fields(self) -> None:
        base_key = compute_render_cache_key(self._base_input())

        mutations: dict[str, dict[str, Any]] = {
            "game_flavor": {"game_flavor": GameFlavor.TBC_ANNIVERSARY},
            "locale": {"locale": "deDE"},
            "utterance_revision_hash": {
                "utterance_revision_hash": sha256_text("Hold the ridge, champion.")
            },
            "voice_profile_revision_hash": {
                "voice_profile_revision_hash": sha256_text("profile-rev-v2")
            },
            "tts_provider_id": {"tts_provider_id": "ming3-tts-0.5b"},
            "tts_model_revision": {"tts_model_revision": "synthetic-v2"},
            "generation_params": {
                "generation_params": {"seed": 43, "pace": 1.0, "nested": {"b": 2, "a": 1}}
            },
            "mastering_preset_hash": {
                "mastering_preset_hash": sha256_text("classic_voiceover_mp3_64k:v2")
            },
        }

        self.assertEqual(len(mutations), 8)
        seen_keys = {base_key}
        for field_name, override in mutations.items():
            mutated_key = compute_render_cache_key(self._base_input(**override))
            self.assertNotEqual(
                mutated_key,
                base_key,
                f"Changing {field_name!r} failed to change render cache key",
            )
            self.assertNotIn(
                mutated_key,
                seen_keys,
                f"Mutated key for {field_name!r} collided with another key",
            )
            seen_keys.add(mutated_key)

    def test_rejects_empty_required_fields_and_non_finite_floats(self) -> None:
        with self.assertRaises(ValueError):
            self._base_input(locale="   ")
        with self.assertRaises(ValueError):
            self._base_input(tts_provider_id="")
        with self.assertRaises(ValueError):
            self._base_input(generation_params={"temperature": float("nan")})
        with self.assertRaises(TypeError):
            compute_render_cache_key({"game_flavor": "classic_era"})  # type: ignore[arg-type]


class TestSelectiveInvalidationWithQueue(unittest.TestCase):
    """End-to-end Layer 1 matrix: VoiceRegistry + InvalidationPlanner + RenderQueueManager."""

    def setUp(self) -> None:
        self._ws_ctx = temp_workspace(prefix="wvr_cache_inv_")
        self.paths: ProjectPaths = self._ws_ctx.__enter__()
        self.db = ProjectDatabase(self.paths.db_path)
        self.db.connect()
        self.db.migrate()
        self.project_id = self.db.ensure_project(
            ProjectConfig(
                project_id="proj-cache-inv",
                name="Cache & Invalidation Matrix",
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
            ),
            self.paths.root,
        )
        self.store = ArtifactStore(self.paths.data_dir)
        self.registry = VoiceRegistry(self.db)
        self.resolver = AssignmentResolver(self.db)
        self.planner = InvalidationPlanner(self.db)
        self.queue = RenderQueueManager(self.db, self.store)

        self.source_id = "src-matrix"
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
                "synthetic_matrix",
                "v1",
                GameFlavor.CLASSIC_ERA.value,
                "enUS",
                sha256_text("synthetic-matrix-v1"),
                "Original synthetic test corpus",
                "{}",
                utc_now_iso(),
            ),
        )

        # Profiles: A (Human Commander), B (Dwarf Smith), C (Exact Override), N (Narrator)
        self.prof_a = self._create_profile(
            "prof_a", "Human Commander", "Deep steady human military commander."
        )
        self.prof_b = self._create_profile(
            "prof_b", "Dwarf Smith", "Gravelly elderly highland runesmith."
        )
        self.prof_c = self._create_profile(
            "prof_c", "Marshal Unique", "Resonant noble garrison marshal."
        )
        self.prof_n = self._create_profile(
            "prof_n", "Chronicle Narrator", "Measured warm storyteller narrator."
        )

        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "human:male:adult:military_commander",
            self.prof_a["id"],
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.ARCHETYPE,
            "dwarf:male:elderly:blacksmith",
            self.prof_b["id"],
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.EXACT_NPC,
            "classic_era:creature:2002",
            self.prof_c["id"],
        )
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.NARRATOR,
            "narrator",
            self.prof_n["id"],
        )

        # NPCs
        self._insert_npc(
            "npc-a",
            2001,
            "Captain Torin",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "military_commander"},
        )
        # Same archetype as NPC A, protected by exact_npc override -> Profile C
        self._insert_npc(
            "npc-c",
            2002,
            "Marshal Aldric",
            race="human",
            sex="male",
            inferred_brief={"age_band": "adult", "role": "military_commander"},
        )
        self._insert_npc(
            "npc-b",
            2003,
            "Runesmith Borin",
            race="dwarf",
            sex="male",
            inferred_brief={"age_band": "elderly", "role": "blacksmith"},
        )
        self._insert_npc("npc-n", 2004, "Waystone Plaque", entity_type="gameobject")

        # 5 utterances across the 4 resolved profiles
        self._insert_utterance_with_rev(
            "utt-a1", "rev-a1", "npc-a", "classic_era:creature:2001", "q:1",
            "Hold the northern watchtower until dawn.",
        )
        self._insert_utterance_with_rev(
            "utt-a2", "rev-a2", "npc-a", "classic_era:creature:2001", "q:2",
            "Sound the horn if riders approach the pass.",
        )
        self._insert_utterance_with_rev(
            "utt-c1", "rev-c1", "npc-c", "classic_era:creature:2002", "q:3",
            "The garrison stands firm upon the ridge.",
        )
        self._insert_utterance_with_rev(
            "utt-b1", "rev-b1", "npc-b", "classic_era:creature:2003", "q:4",
            "Bring me four ingots of mountain iron.",
        )
        self._insert_utterance_with_rev(
            "utt-n1", "rev-n1", "npc-n", "classic_era:gameobject:2004", "o:5",
            "Here ends the old road into the misty valley.",
        )

        self.preset_id = "classic_voiceover_mp3_64k"
        self.preset_hash = sha256_text("classic_voiceover_mp3_64k:v1")

    def tearDown(self) -> None:
        self.db.close()
        self._ws_ctx.__exit__(None, None, None)

    def _create_profile(self, slug: str, name: str, instruction: str) -> dict[str, Any]:
        return self.registry.create_profile(
            self.project_id,
            slug=slug,
            display_name=name,
            description=f"Notes for {name}",
            creation_method=CreationMethod.VOICE_DESIGN,
            rights_status="original_design",
            consent_notes="Original synthetic voice design.",
            design_instruction=instruction,
            status=ProfileStatus.APPROVED,
            reviewed_by="director",
        )

    def _insert_npc(
        self,
        npc_id: str,
        entity_id: int,
        name: str,
        *,
        entity_type: str = "creature",
        race: str | None = None,
        sex: str | None = None,
        inferred_brief: dict[str, Any] | None = None,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO npc (
                id, project_id, game_flavor, entity_type, entity_id, locale,
                name, race, sex, inferred_brief_json, source_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                npc_id,
                self.project_id,
                GameFlavor.CLASSIC_ERA.value,
                entity_type,
                entity_id,
                "enUS",
                name,
                race,
                sex,
                json.dumps(inferred_brief) if inferred_brief is not None else None,
                self.source_id,
            ),
        )

    def _insert_utterance_with_rev(
        self,
        utt_id: str,
        rev_id: str,
        npc_id: str,
        speaker_key: str,
        source_identifier: str,
        text: str,
    ) -> None:
        now = utc_now_iso()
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
                    source_identifier,
                    npc_id,
                    speaker_key,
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
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev_id,
                    utt_id,
                    1,
                    text,
                    sha256_text(text),
                    "det-v1.0",
                    "{}",
                    "[]",
                    "none",
                    ApprovalStatus.APPROVED.value,
                    now,
                ),
            )

    def _build_and_approve_all(
        self, provider: _CountingSyntheticProvider
    ) -> dict[str, dict[str, Any]]:
        build_rep = self.queue.build_queue(
            self.project_id,
            provider_id=provider.provider_id,
            model_revision=provider.model_revision,
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 11},
        )
        self.assertEqual(build_rep.created, 5)
        self.assertEqual(build_rep.cache_hits, 0)

        run_rep = self.queue.run_batch(self.project_id, provider)
        self.assertEqual(run_rep.processed, 5)
        self.assertEqual(run_rep.succeeded, 5)
        self.assertEqual(len(provider.synthesized_job_ids), 5)

        jobs_by_rev: dict[str, dict[str, Any]] = {}
        for job in self.queue.list_jobs(self.project_id, state=JobState.SUCCEEDED):
            approved = self.queue.mark_approved(job["id"])
            jobs_by_rev[str(approved["utterance_revision_id"])] = approved
        return jobs_by_rev

    def test_non_acoustic_metadata_edits_preserve_cache_keys_and_cache_hits(self) -> None:
        provider = _CountingSyntheticProvider()
        initial_jobs = self._build_and_approve_all(provider)
        initial_b_hash = self.prof_b["profile_revision_hash"]
        initial_b_cache_key = initial_jobs["rev-b1"]["cache_key"]

        # Update non-acoustic profile metadata (display_name, description, consent_notes)
        updated_b = self.registry.update_profile_metadata(
            self.prof_b["id"],
            display_name="Master Runesmith Borin (Renamed UI Label)",
            description="Added reviewer notes and UI bookmark info.",
            consent_notes="Original synthetic voice design - reviewed twice.",
        )
        self.assertEqual(updated_b["profile_revision_hash"], initial_b_hash)

        # Update non-acoustic NPC UI metadata (subname, zones_json)
        self.db.execute(
            "UPDATE npc SET subname = ?, zones_json = ? WHERE id = ?",
            ("Highland Forge Guild", '["Ironridge"]', "npc-b"),
        )

        # Compute cache key directly -> strictly unchanged
        rev_b_row = self.db.fetchone(
            "SELECT spoken_text_sha256 FROM utterance_revision WHERE id = ?", ("rev-b1",)
        )
        assert rev_b_row is not None
        recomputed = compute_render_cache_key(
            RenderCacheKeyInput(
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                utterance_revision_hash=str(rev_b_row["spoken_text_sha256"]),
                voice_profile_revision_hash=updated_b["profile_revision_hash"],
                tts_provider_id=provider.provider_id,
                tts_model_revision=provider.model_revision,
                generation_params={"seed": 11},
                mastering_preset_hash=self.preset_hash,
            )
        )
        self.assertEqual(recomputed, initial_b_cache_key)

        # Rebuilding the queue produces 5/5 cache hits and 0 new jobs
        build_rep = self.queue.build_queue(
            self.project_id,
            provider_id=provider.provider_id,
            model_revision=provider.model_revision,
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 11},
        )
        self.assertEqual(build_rep.created, 0)
        self.assertEqual(build_rep.cache_hits, 5)
        self.assertEqual(build_rep.total_considered, 5)

    def test_selective_invalidation_matrix_modifying_profile_a_preserves_profile_b_and_overrides(
        self,
    ) -> None:
        provider = _CountingSyntheticProvider()
        initial_jobs = self._build_and_approve_all(provider)
        provider.synthesized_job_ids.clear()

        # 1. Bump Profile A acoustically (v1 -> v2, retiring v1)
        prof_a_v2 = self.registry.bump_profile(
            self.prof_a["id"],
            retire_previous=True,
            design_instruction="Slightly rougher, deeper imperial commander v2.",
        )
        self.registry.approve_profile(prof_a_v2["id"], reviewed_by="director")
        self.assertNotEqual(
            prof_a_v2["profile_revision_hash"], self.prof_a["profile_revision_hash"]
        )

        # 2. Run InvalidationPlanner -> ONLY Profile A's jobs cancelled
        inv_report = self.planner.invalidate_for_profile_change(
            self.project_id,
            self.prof_a["id"],
            prof_a_v2["id"],
        )
        self.assertEqual(inv_report.affected_npc_ids, ("npc-a",))
        self.assertEqual(inv_report.affected_utterance_ids, ("utt-a1", "utt-a2"))
        self.assertEqual(
            set(inv_report.invalidated_job_ids),
            {initial_jobs["rev-a1"]["id"], initial_jobs["rev-a2"]["id"]},
        )
        self.assertEqual(
            set(inv_report.untouched_job_ids),
            {
                initial_jobs["rev-b1"]["id"],
                initial_jobs["rev-c1"]["id"],
                initial_jobs["rev-n1"]["id"],
            },
        )

        # 3. Rebuild queue -> ONLY the 2 Profile A utterances enqueue; B, C, N are cache hits!
        rebuild_rep = self.queue.build_queue(
            self.project_id,
            provider_id=provider.provider_id,
            model_revision=provider.model_revision,
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 11},
        )
        self.assertEqual(rebuild_rep.created, 2)
        self.assertEqual(rebuild_rep.cache_hits, 3)
        self.assertEqual(rebuild_rep.skipped_excluded, 0)
        self.assertEqual(rebuild_rep.total_considered, 5)

        pending_jobs = self.queue.list_jobs(self.project_id, state=JobState.PENDING)
        self.assertEqual(len(pending_jobs), 2)
        self.assertEqual(
            {j["utterance_revision_id"] for j in pending_jobs},
            {"rev-a1", "rev-a2"},
        )
        for pending in pending_jobs:
            self.assertEqual(pending["voice_profile_id"], prof_a_v2["id"])
            self.assertNotEqual(
                pending["cache_key"],
                initial_jobs[pending["utterance_revision_id"]]["cache_key"],
            )

        # 4. Run batch -> synthesizes ONLY the 2 Profile A v2 jobs
        run_rep = self.queue.run_batch(self.project_id, provider)
        self.assertEqual(run_rep.processed, 2)
        self.assertEqual(run_rep.succeeded, 2)
        self.assertEqual(run_rep.cache_hits, 0)
        self.assertEqual(len(provider.synthesized_job_ids), 2)

        # Profile B, exact-override Profile C, and Narrator jobs remain approved & untouched
        for rev_id in ("rev-b1", "rev-c1", "rev-n1"):
            job_row = self.queue.get_job(initial_jobs[rev_id]["id"])
            assert job_row is not None
            self.assertEqual(job_row["state"], JobState.APPROVED.value)
            self.assertEqual(
                job_row["master_artifact_id"],
                initial_jobs[rev_id]["master_artifact_id"],
            )

        # 5. In-place delivery anchor modification on Profile B invalidates ONLY Profile B
        provider.synthesized_job_ids.clear()
        self.registry.set_delivery_anchor(
            self.prof_b["id"],
            "urgent",
            style_params={"pace": 1.2, "energy": 0.85},
        )
        job_b = self.queue.get_job(initial_jobs["rev-b1"]["id"])
        self.assertEqual(job_b["state"], JobState.CANCELLED)
        self.assertEqual(job_b["error_code"], "E_VOICE_PROFILE_INVALIDATED")
        inv_b = self.planner.invalidate_for_profile_change(
            self.project_id,
            self.prof_b["id"],
            new_profile_id=None,
        )
        self.assertEqual(inv_b.invalidated_job_ids, ())

        rebuild_b = self.queue.build_queue(
            self.project_id,
            provider_id=provider.provider_id,
            model_revision=provider.model_revision,
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 11},
        )
        self.assertEqual(rebuild_b.created, 1)
        self.assertEqual(rebuild_b.cache_hits, 4)

        run_b = self.queue.run_batch(self.project_id, provider)
        self.assertEqual(run_b.processed, 1)
        self.assertEqual(run_b.succeeded, 1)
        self.assertEqual(len(provider.synthesized_job_ids), 1)

        # 6. Assignment override moving NPC B to Profile C invalidates ONLY NPC B
        provider.synthesized_job_ids.clear()
        self.resolver.add_assignment(
            self.project_id,
            AssignmentScope.EXACT_NPC,
            "classic_era:creature:2003",
            self.prof_c["id"],
        )
        inv_assign = self.planner.invalidate_for_assignment_change(self.project_id)
        self.assertEqual(inv_assign.affected_npc_ids, ("npc-b",))
        self.assertEqual(len(inv_assign.invalidated_job_ids), 1)

        rebuild_assign = self.queue.build_queue(
            self.project_id,
            provider_id=provider.provider_id,
            model_revision=provider.model_revision,
            mastering_preset_id=self.preset_id,
            mastering_preset_hash=self.preset_hash,
            generation_params={"seed": 11},
        )
        self.assertEqual(rebuild_assign.created, 1)
        self.assertEqual(rebuild_assign.cache_hits, 4)


if __name__ == "__main__":
    unittest.main()
