"""Unit tests for optional structured LLM speech reviser and NPC casting-brief orchestrator."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    CastingBrief,
    DynamicVarPolicy,
    GameFlavor,
    InsufficientVramError,
    ProjectConfig,
    ProviderError,
    TextSchemaValidationError,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal, TextProvider
from wow_voice_remaker.providers.mock_text import LoopbackMockLLMServer
from wow_voice_remaker.providers.text_openai import (
    MAX_OPT_IN_CONTEXT_TOKENS,
    ContextBudgetConfig,
    ContextBudgetExceededError,
    OpenAICompatibleTextProvider,
)
from wow_voice_remaker.text import (
    ALLOWED_NPC_FACT_KEYS,
    ALLOWED_REVISION_CONTEXT_KEYS,
    RULESET_VERSION,
    LLMReviser,
    PronunciationDictionary,
    PronunciationEntry,
)
from wow_voice_remaker.workers.gpu_probe import MockGpuProbe


class _StubTextProvider:
    """Lightweight local test double implementing `TextProvider` with request capture."""

    def __init__(
        self,
        *,
        provider_id: str = "stub-text-provider",
        model_id: str = "stub-qwen3.8-27b",
        revision_proposal: SpeechRevisionProposal | None = None,
        casting_brief: CastingBrief | None = None,
        revision_error: Exception | None = None,
        brief_error: Exception | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._model_id = model_id
        self._revision_proposal = revision_proposal
        self._casting_brief = casting_brief
        self._revision_error = revision_error
        self._brief_error = brief_error
        self.revision_calls: list[dict[str, Any]] = []
        self.brief_calls: list[dict[str, Any]] = []

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def infer_casting_brief(self, npc_facts: dict[str, Any]) -> CastingBrief:
        self.brief_calls.append(dict(npc_facts))
        if self._brief_error is not None:
            raise self._brief_error
        assert self._casting_brief is not None
        return self._casting_brief

    def propose_speech_revision(
        self,
        *,
        source_text: str,
        deterministic_text: str,
        context_facts: dict[str, Any],
    ) -> SpeechRevisionProposal:
        self.revision_calls.append(
            {
                "source_text": source_text,
                "deterministic_text": deterministic_text,
                "context_facts": dict(context_facts),
            }
        )
        if self._revision_error is not None:
            raise self._revision_error
        assert self._revision_proposal is not None
        return self._revision_proposal


class TestLLMReviser(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.db = ProjectDatabase(self.root / "project.sqlite3")
        self.db.connect()
        self.db.migrate()
        self.db.ensure_project(ProjectConfig(project_id="proj-1", name="Classic Slice"), self.root)

        now = utc_now_iso()
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO corpus_source (
                    id, project_id, adapter_id, source_name, upstream_revision,
                    game_flavor, locale, import_sha256, license_notes,
                    stats_json, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "src-1",
                    "proj-1",
                    "voiceover_csv",
                    "synthetic",
                    "v1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    sha256_text("fixture"),
                    "Original synthetic test fixture",
                    "{}",
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO npc (
                    id, project_id, game_flavor, entity_type, entity_id,
                    locale, name, subname, display_ids_json, race, sex,
                    faction, rank, zones_json, factual_meta_json, inferred_brief_json,
                    source_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "npc-1",
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "creature",
                    1001,
                    "enUS",
                    "Marshal Aldric Stonehelm",
                    "Commander of Osthaven Watch",
                    json.dumps([4102]),
                    "human",
                    "male",
                    "Osthaven Guard",
                    "elite",
                    json.dumps(["Osthaven", "Kaelthar Keep"]),
                    json.dumps(
                        {
                            "role_hint": "commander",
                            "quest_topics": ["frontier_defense", "supply_lines"],
                            "secret_internal_note": "MUST_NOT_LEAK",
                        }
                    ),
                    json.dumps({"stale_inferred_marker": "MUST_NOT_BE_SENT_AS_FACT"}),
                    "src-1",
                ),
            )

        self.source_text = (
            "|cffffd100Greetings, $N!|r Bring x5 rations to Capt. Thalor at Valdris for 10g 5s."
        )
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
                    "utt-1",
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "accept",
                    "quest:301",
                    "npc-1",
                    "classic_era:creature:1001",
                    self.source_text,
                    sha256_text(self.source_text),
                    json.dumps({"private_dump": "SHOULD_NOT_BE_SENT"}),
                    "src-1",
                    now,
                ),
            )

        PronunciationDictionary(
            [
                PronunciationEntry(term="Valdris", spoken_form="Vahl-driss"),
                PronunciationEntry(term="Thalor", spoken_form="Thah-lor"),
                PronunciationEntry(term="Zulveth", spoken_form="Zool-veth"),
                PronunciationEntry(term="Thal", spoken_form="unrelated partial name"),
            ]
        ).save_to_db(self.db, "proj-1")

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def test_stub_conforms_to_text_provider_protocol(self) -> None:
        provider = _StubTextProvider()
        self.assertIsInstance(provider, TextProvider)

    def test_propose_revision_runs_deterministic_first_and_persists_structured_fields(self) -> None:
        proposal = SpeechRevisionProposal(
            spoken_text=(
                "Greetings, adventurer! Bring 5 rations to Captain Thah-lor at Vahl-driss, "
                "and claim 10 gold and 5 silver."
            ),
            delivery_labels=("commanding", "measured"),
            changes=(
                {
                    "before": "for 10 gold and 5 silver.",
                    "after": ", and claim 10 gold and 5 silver.",
                    "reason": "Clarify spoken pause before reward amount.",
                },
            ),
            confidence=0.88,
            evidence=("utterance.content_type", "npc.subname"),
            model_id="stub-qwen3.8-27b",
        )
        provider = _StubTextProvider(revision_proposal=proposal)
        reviser = LLMReviser(self.db, provider, confidence_threshold=0.75)

        outcome = reviser.propose_revision("utt-1")
        self.assertTrue(outcome.used_llm)
        self.assertFalse(outcome.fallback_used)
        self.assertEqual(outcome.revision_number, 1)
        # High-confidence revisions become DRAFT (never auto-approved)
        self.assertEqual(outcome.approval_status, ApprovalStatus.DRAFT.value)
        self.assertEqual(outcome.llm_model_id, "stub-qwen3.8-27b")
        self.assertEqual(outcome.confidence, 0.88)

        # Confirm deterministic normalization ran BEFORE calling TextProvider
        self.assertEqual(len(provider.revision_calls), 1)
        call = provider.revision_calls[0]
        self.assertEqual(call["source_text"], self.source_text)
        self.assertEqual(
            call["deterministic_text"],
            "Greetings, adventurer! Bring 5 rations to Captain Thah-lor at Vahl-driss "
            "for 10 gold and 5 silver.",
        )

        # Confirm strictly scoped factual context (no raw payload or unrelated terms)
        ctx = call["context_facts"]
        self.assertTrue(set(ctx.keys()).issubset(ALLOWED_REVISION_CONTEXT_KEYS))
        self.assertEqual(ctx["npc_name"], "Marshal Aldric Stonehelm")
        self.assertEqual(ctx["zone"], "Osthaven")
        hint_terms = {h["term"] for h in ctx["pronunciation_hints"]}
        self.assertEqual(hint_terms, {"Valdris", "Thalor"})
        self.assertNotIn("Zulveth", hint_terms)

        # Verify persisted DB record and immutable source_text
        rev_row = self.db.fetchone(
            "SELECT * FROM utterance_revision WHERE id = ?", (outcome.revision_id,)
        )
        assert rev_row is not None
        self.assertEqual(rev_row["ruleset_version"], RULESET_VERSION)
        self.assertEqual(rev_row["llm_model_id"], "stub-qwen3.8-27b")
        self.assertAlmostEqual(float(rev_row["confidence"]), 0.88)
        self.assertEqual(rev_row["approval_status"], ApprovalStatus.DRAFT.value)
        evidence_obj = json.loads(rev_row["evidence_json"])
        self.assertEqual(evidence_obj["evidence"], ["utterance.content_type", "npc.subname"])
        delivery_obj = json.loads(rev_row["delivery_plan_json"])
        self.assertEqual(delivery_obj["style"], "commanding")
        self.assertEqual(delivery_obj["tags"], ["commanding", "measured"])

        utt_row = self.db.fetchone("SELECT source_text FROM utterance WHERE id = ?", ("utt-1",))
        assert utt_row is not None
        self.assertEqual(utt_row["source_text"], self.source_text)

    def test_low_confidence_proposal_forced_to_needs_review(self) -> None:
        proposal = SpeechRevisionProposal(
            spoken_text="Greetings, adventurer! Bring five rations promptly.",
            delivery_labels=("urgent",),
            changes=({"before": "5", "after": "five", "reason": "Spoken emphasis"},),
            confidence=0.62,
            evidence=("utterance.content_type",),
            model_id="stub-qwen3.8-27b",
        )
        provider = _StubTextProvider(revision_proposal=proposal)
        reviser = LLMReviser(self.db, provider, confidence_threshold=0.75)

        outcome = reviser.propose_revision("utt-1")
        self.assertTrue(outcome.used_llm)
        self.assertEqual(outcome.approval_status, ApprovalStatus.NEEDS_REVIEW.value)
        self.assertNotEqual(outcome.approval_status, ApprovalStatus.APPROVED.value)

        row = self.db.fetchone(
            """
            SELECT approval_status, confidence, evidence_json
            FROM utterance_revision
            WHERE id = ?
            """,
            (outcome.revision_id,),
        )
        assert row is not None
        self.assertEqual(row["approval_status"], ApprovalStatus.NEEDS_REVIEW.value)
        self.assertAlmostEqual(float(row["confidence"]), 0.62)
        self.assertTrue(json.loads(row["evidence_json"])["needs_review"])

    def test_provider_failure_falls_back_gracefully_to_deterministic_revision(self) -> None:
        provider = _StubTextProvider(revision_error=ProviderError("LLM endpoint timed out"))
        reviser = LLMReviser(self.db, provider, confidence_threshold=0.75)

        outcome = reviser.propose_revision("utt-1", fallback_to_deterministic=True)
        self.assertFalse(outcome.used_llm)
        self.assertTrue(outcome.fallback_used)
        self.assertIn("timed out", outcome.fallback_reason or "")
        self.assertIsNone(outcome.llm_model_id)
        self.assertIsNone(outcome.confidence)
        self.assertEqual(outcome.approval_status, ApprovalStatus.DRAFT.value)
        self.assertEqual(
            outcome.spoken_text,
            "Greetings, adventurer! Bring 5 rations to Captain Thah-lor at Vahl-driss "
            "for 10 gold and 5 silver.",
        )

        # When fallback_to_deterministic=False, error propagates without creating a row
        before_count = len(self.db.fetchall("SELECT id FROM utterance_revision"))
        with self.assertRaises(ProviderError):
            reviser.propose_revision("utt-1", fallback_to_deterministic=False)
        after_count = len(self.db.fetchall("SELECT id FROM utterance_revision"))
        self.assertEqual(after_count, before_count)

    def test_schema_invalid_proposal_falls_back_or_raises(self) -> None:
        bad_proposal = SpeechRevisionProposal(
            spoken_text="Valid text",
            delivery_labels=("neutral",),
            changes=(),
            confidence=0.9,
            evidence=(),  # Forbidden: missing evidence citations
            model_id="stub-qwen3.8-27b",
        )
        provider = _StubTextProvider(revision_proposal=bad_proposal)
        reviser = LLMReviser(self.db, provider)

        with self.assertRaises(TextSchemaValidationError):
            reviser.propose_revision("utt-1", fallback_to_deterministic=False)

        fallback = reviser.propose_revision("utt-1", fallback_to_deterministic=True)
        self.assertTrue(fallback.fallback_used)
        self.assertFalse(fallback.used_llm)

    def test_silent_texture_does_not_prompt_invented_dialogue(self) -> None:
        raw = "|Ticon:24|t$B"
        self.db.execute(
            """
            INSERT INTO utterance (
                id, project_id, game_flavor, locale, content_type, source_identifier, npc_id,
                speaker_key, source_text, source_text_sha256,
                raw_payload_json, source_id, created_at
            )
            SELECT 'utt-icon', project_id, game_flavor, locale, content_type, 'quest:302', npc_id,
                   speaker_key, ?, ?, '{}', source_id, created_at
            FROM utterance WHERE id='utt-1'
            """,
            (raw, sha256_text(raw)),
        )
        provider = _StubTextProvider(revision_error=AssertionError("unexpected speech request"))
        outcome = LLMReviser(self.db, provider).propose_revision("utt-icon")
        self.assertFalse(provider.revision_calls)
        self.assertFalse(outcome.used_llm)
        self.assertEqual(outcome.approval_status, ApprovalStatus.NEEDS_REVIEW.value)
        self.assertEqual(outcome.spoken_text, "")

    def test_model_reintroduced_player_fields_require_review(self) -> None:
        proposal = SpeechRevisionProposal(
            spoken_text="Greetings, $N! Bring the %s.",
            delivery_labels=("urgent",), changes=(), confidence=0.99,
            evidence=("utterance.content_type",), model_id="stub",
        )
        provider = _StubTextProvider(revision_proposal=proposal)
        outcome = LLMReviser(self.db, provider).propose_revision("utt-1")
        self.assertTrue(outcome.used_llm)
        self.assertEqual(outcome.approval_status, "needs_review")
        row = self.db.fetchone(
            "SELECT dynamic_var_status FROM utterance_revision WHERE id=?", (outcome.revision_id,)
        )
        self.assertEqual(row["dynamic_var_status"], "unsupported_dynamic")

    def test_omit_dynamic_skips_llm_call_and_persists_excluded_status(self) -> None:
        provider = _StubTextProvider(revision_error=AssertionError("LLM must not be called"))
        reviser = LLMReviser(self.db, provider)
        outcome = reviser.propose_revision("utt-1", policy=DynamicVarPolicy.OMIT_DYNAMIC)
        self.assertFalse(outcome.used_llm)
        self.assertEqual(outcome.deterministic_result.dynamic_var_status, "excluded_dynamic")
        self.assertEqual(len(provider.revision_calls), 0)

    def test_infer_npc_casting_brief_writes_only_inferred_brief_json(self) -> None:
        brief = CastingBrief(
            age_band="adult",
            pitch="low",
            texture="rough",
            pace="measured",
            energy="restrained",
            accent_family="fantasy_highland",
            role="military_commander",
            confidence=0.72,
            evidence=("npc.subname", "npc.faction", "quest_topics"),
        )
        provider = _StubTextProvider(casting_brief=brief)
        reviser = LLMReviser(self.db, provider, confidence_threshold=0.75)

        before_row = dict(self.db.fetchone("SELECT * FROM npc WHERE id = ?", ("npc-1",)) or {})
        outcome = reviser.infer_npc_casting_brief("npc-1")

        self.assertEqual(outcome.npc_id, "npc-1")
        self.assertEqual(outcome.brief, brief)
        self.assertTrue(outcome.needs_review)  # 0.72 < 0.75

        # Verify ONLY scoped factual fields were sent (never inferred_brief_json or private notes)
        self.assertEqual(len(provider.brief_calls), 1)
        sent_facts = provider.brief_calls[0]
        self.assertTrue(set(sent_facts.keys()).issubset(ALLOWED_NPC_FACT_KEYS))
        self.assertEqual(sent_facts["name"], "Marshal Aldric Stonehelm")
        self.assertEqual(sent_facts["race"], "human")
        self.assertEqual(sent_facts["sex"], "male")
        self.assertEqual(sent_facts["quest_topics"], ["frontier_defense", "supply_lines"])
        self.assertNotIn("secret_internal_note", sent_facts)
        self.assertNotIn("stale_inferred_marker", sent_facts)
        self.assertNotIn("inferred_brief_json", sent_facts)

        # Verify ONLY `inferred_brief_json` changed; every factual column is identical
        after_row = dict(self.db.fetchone("SELECT * FROM npc WHERE id = ?", ("npc-1",)) or {})
        for factual_col in (
            "entity_type",
            "entity_id",
            "game_flavor",
            "locale",
            "name",
            "subname",
            "display_ids_json",
            "race",
            "sex",
            "faction",
            "rank",
            "zones_json",
            "factual_meta_json",
            "source_id",
        ):
            self.assertEqual(after_row[factual_col], before_row[factual_col], factual_col)

        stored_brief = json.loads(after_row["inferred_brief_json"])
        self.assertEqual(stored_brief["age_band"], "adult")
        self.assertEqual(stored_brief["role"], "military_commander")
        self.assertEqual(stored_brief["evidence"], ["npc.subname", "npc.faction", "quest_topics"])
        self.assertAlmostEqual(stored_brief["confidence"], 0.72)
        self.assertTrue(stored_brief["needs_review"])
        self.assertEqual(stored_brief["model_id"], "stub-qwen3.8-27b")

    def test_missing_provider_fallback_and_invalid_brief_rejected(self) -> None:
        reviser_none = LLMReviser(self.db, None)
        outcome = reviser_none.propose_revision("utt-1", fallback_to_deterministic=True)
        self.assertFalse(outcome.used_llm)
        self.assertTrue(outcome.fallback_used)

        with self.assertRaises(ProviderError):
            reviser_none.propose_revision("utt-1", fallback_to_deterministic=False)

        with self.assertRaises(ProviderError):
            reviser_none.infer_npc_casting_brief("npc-1")

        bad_brief = CastingBrief(
            age_band="adult",
            pitch="low",
            texture="rough",
            pace="measured",
            energy="restrained",
            accent_family="fantasy_highland",
            role="military_commander",
            confidence=1.5,  # Invalid: > 1.0
            evidence=("npc.subname",),
        )
        reviser_bad = LLMReviser(self.db, _StubTextProvider(casting_brief=bad_brief))
        with self.assertRaises(TextSchemaValidationError):
            reviser_bad.infer_npc_casting_brief("npc-1")

        with self.assertRaises(LookupError):
            reviser_bad.infer_npc_casting_brief("nonexistent-npc")

    def test_unsupported_tokens_force_needs_review_even_with_high_llm_confidence(self) -> None:
        with self.db.transaction():
            bad_src = "Speak with $Z regarding <name>."
            self.db.execute(
                """
                INSERT INTO utterance (
                    id, project_id, game_flavor, locale, content_type,
                    source_identifier, npc_id, speaker_key, source_text,
                    source_text_sha256, raw_payload_json, source_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "utt-unsupported",
                    "proj-1",
                    GameFlavor.CLASSIC_ERA.value,
                    "enUS",
                    "gossip",
                    "gossip:99",
                    "npc-1",
                    "classic_era:creature:1001",
                    bad_src,
                    sha256_text(bad_src),
                    "{}",
                    "src-1",
                    utc_now_iso(),
                ),
            )

        proposal = SpeechRevisionProposal(
            spoken_text="Speak with the quartermaster regarding your inquiry.",
            delivery_labels=("calm",),
            changes=(),
            confidence=0.96,
            evidence=("npc.name",),
            model_id="stub-qwen3.8-27b",
        )
        reviser = LLMReviser(self.db, _StubTextProvider(revision_proposal=proposal))
        outcome = reviser.propose_revision("utt-unsupported")
        self.assertEqual(outcome.approval_status, ApprovalStatus.NEEDS_REVIEW.value)

    def test_context_budget_and_insufficient_vram_errors_fallback_safely(self) -> None:
        budget_err = ContextBudgetExceededError(
            "Estimated 40000 tokens exceeds 32768 limit",
            estimated_tokens=40_000,
            max_context_tokens=32_768,
            output_reserve_tokens=2_048,
        )
        budget_reviser = LLMReviser(self.db, _StubTextProvider(revision_error=budget_err))

        # Fallback disabled -> propagates ContextBudgetExceededError without mutating DB
        before_rows = len(self.db.fetchall("SELECT id FROM utterance_revision"))
        with self.assertRaises(ContextBudgetExceededError):
            budget_reviser.propose_revision("utt-1", fallback_to_deterministic=False)
        self.assertEqual(len(self.db.fetchall("SELECT id FROM utterance_revision")), before_rows)

        # Fallback enabled -> persists deterministic revision, preserves source_text, never approves
        fb_budget = budget_reviser.propose_revision("utt-1", fallback_to_deterministic=True)
        self.assertFalse(fb_budget.used_llm)
        self.assertTrue(fb_budget.fallback_used)
        self.assertEqual(fb_budget.approval_status, ApprovalStatus.DRAFT.value)
        rev_row = self.db.fetchone(
            "SELECT evidence_json, transformation_log_json FROM utterance_revision WHERE id = ?",
            (fb_budget.revision_id,),
        )
        assert rev_row is not None
        self.assertEqual(
            json.loads(rev_row["evidence_json"])["fallback_error_code"],
            "context_length_exceeded",
        )

        # InsufficientVramError (e.g., 512K gate rejected on 32 GB GPU) falls back cleanly
        vram_err = InsufficientVramError(
            "512K context requires 39936 MiB; only 32256 MiB free",
            measured_free_mb=32_256,
            required_mb=38_400,
            safety_margin_mb=1_536,
        )
        vram_reviser = LLMReviser(self.db, _StubTextProvider(revision_error=vram_err))
        with self.assertRaises(InsufficientVramError):
            vram_reviser.propose_revision("utt-1", fallback_to_deterministic=False)

        fb_vram = vram_reviser.propose_revision("utt-1", fallback_to_deterministic=True)
        self.assertFalse(fb_vram.used_llm)
        self.assertTrue(fb_vram.fallback_used)
        self.assertEqual(fb_vram.approval_status, ApprovalStatus.DRAFT.value)
        vram_row = self.db.fetchone(
            "SELECT evidence_json FROM utterance_revision WHERE id = ?",
            (fb_vram.revision_id,),
        )
        assert vram_row is not None
        self.assertEqual(
            json.loads(vram_row["evidence_json"])["fallback_error_code"],
            "E_INSUFFICIENT_VRAM",
        )

        # Source text remains strictly immutable
        utt_row = self.db.fetchone("SELECT source_text FROM utterance WHERE id = ?", ("utt-1",))
        assert utt_row is not None
        self.assertEqual(utt_row["source_text"], self.source_text)

    def test_glimmer_loopback_reviser_decoupled_from_voice_profiles_and_synthesis(self) -> None:
        now = utc_now_iso()
        with self.db.transaction():
            self.db.execute(
                """
                INSERT INTO voice_profile (
                    id, project_id, slug, version, display_name, description,
                    creation_method, rights_status, consent_notes, provider_id,
                    model_revision, supported_languages_json, profile_revision_hash,
                    status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "vp-1",
                    "proj-1",
                    "osthaven-commander",
                    1,
                    "Osthaven Commander Voice",
                    "Original synthetic voice designed for testing.",
                    "voice_design",
                    "original_synthetic",
                    "Original synthetic test voice.",
                    "synthetic-tts-local",
                    "v1",
                    json.dumps(["enUS"]),
                    sha256_text("vp-1-v1"),
                    "approved",
                    now,
                ),
            )
            self.db.execute(
                """
                INSERT INTO voice_assignment (
                    id, project_id, scope_type, scope_key, voice_profile_id,
                    priority, active, assigned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "va-1",
                    "proj-1",
                    "exact_npc",
                    "classic_era:creature:1001",
                    "vp-1",
                    100,
                    1,
                    now,
                ),
            )

        before_vp = dict(
            self.db.fetchone("SELECT * FROM voice_profile WHERE id = ?", ("vp-1",)) or {}
        )
        before_va = dict(
            self.db.fetchone("SELECT * FROM voice_assignment WHERE id = ?", ("va-1",)) or {}
        )

        with LoopbackMockLLMServer(
            mode="valid",
            model_id="glimmer-local",
            expected_project="wowvoice",
            require_strict_json_schema=True,
        ) as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                project_id="wowvoice",
                max_retries=0,
            )
            reviser = LLMReviser(self.db, provider, confidence_threshold=0.75)
            self.assertTrue(reviser.probe_provider())

            rev_outcome = reviser.propose_revision("utt-1")
            self.assertTrue(rev_outcome.used_llm)
            self.assertEqual(rev_outcome.approval_status, ApprovalStatus.DRAFT.value)
            brief_outcome = reviser.infer_npc_casting_brief("npc-1")
            self.assertEqual(brief_outcome.model_id, "glimmer-local")

            # Verify no voice_profile or synthesis data was ever sent to LLM
            for req in server.recorded_requests:
                self.assertNotIn("vp-1", req.raw_body)
                self.assertNotIn("Osthaven Commander Voice", req.raw_body)
                self.assertNotIn("voice_profile", req.raw_body)

            # Truncated finish_reason='length' falls back cleanly without partial adoption
            server.set_mode("finish_reason_length")
            self.assertFalse(reviser.probe_provider())
            fb_len = reviser.propose_revision("utt-1", fallback_to_deterministic=True)
            self.assertFalse(fb_len.used_llm)
            self.assertTrue(fb_len.fallback_used)

            # 512K VRAM rejection on 32 GB GPU falls back cleanly inside LLMReviser
            server.set_mode("valid")
            gated_provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                context_budget=ContextBudgetConfig(
                    target_context_tokens=MAX_OPT_IN_CONTEXT_TOKENS,
                    allow_long_context_512k=True,
                ),
                gpu_probe=MockGpuProbe(vram_total_mb=32_768, vram_used_mb=512),
            )
            gated_reviser = LLMReviser(self.db, gated_provider)
            self.assertFalse(gated_reviser.probe_provider())
            fb_gated = gated_reviser.propose_revision("utt-1", fallback_to_deterministic=True)
            self.assertTrue(fb_gated.fallback_used)
            self.assertFalse(fb_gated.used_llm)

        # voice_profile, voice_assignment, and utterance.source_text are 100% untouched
        after_vp = dict(
            self.db.fetchone("SELECT * FROM voice_profile WHERE id = ?", ("vp-1",)) or {}
        )
        after_va = dict(
            self.db.fetchone("SELECT * FROM voice_assignment WHERE id = ?", ("va-1",)) or {}
        )
        self.assertEqual(after_vp, before_vp)
        self.assertEqual(after_va, before_va)
        utt_row = self.db.fetchone("SELECT source_text FROM utterance WHERE id = ?", ("utt-1",))
        assert utt_row is not None
        self.assertEqual(utt_row["source_text"], self.source_text)

        # Static import check: llm_reviser stays decoupled from voices/audio/synthesis/export
        reviser_src = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "wow_voice_remaker"
            / "text"
            / "llm_reviser.py"
        )
        tree = ast.parse(reviser_src.read_text(encoding="utf-8"))
        forbidden_prefixes = (
            "wow_voice_remaker.voices",
            "wow_voice_remaker.audio",
            "wow_voice_remaker.export",
            "wow_voice_remaker.providers.synthetic_tts",
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith(forbidden_prefixes), alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith(forbidden_prefixes), node.module)

        # Missing provider returns False for probe_provider()
        self.assertFalse(LLMReviser(self.db, None).probe_provider())


if __name__ == "__main__":
    unittest.main()
