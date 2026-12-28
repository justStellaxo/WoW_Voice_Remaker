"""Layer 1 unit tests for domain enums, canonical keys, hashing, and error hierarchy."""

from __future__ import annotations

import dataclasses
import unittest

from tests.helpers import temp_dir
from wow_voice_remaker.domain import (
    ApprovalStatus,
    ArchiveSecurityError,
    AssignmentScope,
    AudioMasteringError,
    CapabilitySet,
    CastingBrief,
    ConfigError,
    ContentType,
    CreationMethod,
    DeliveryPlan,
    DoctorReport,
    DynamicVarPolicy,
    ExportValidationError,
    GameFlavor,
    IncompatibleSchemaError,
    InsufficientVramError,
    JobState,
    ModelRecipe,
    ModelTask,
    ModelTier,
    ProfileStatus,
    ProjectConfig,
    ProvenanceError,
    ProviderError,
    QCStatus,
    RecipeValidationError,
    RemakerError,
    SchemaError,
    SecurityError,
    SpeakerKey,
    TextSchemaValidationError,
    UtteranceKey,
    VoiceArchetype,
    WorkerError,
    canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_now_iso,
)


class TestDomainEnums(unittest.TestCase):
    def test_game_flavor_values(self) -> None:
        self.assertEqual(
            [f.value for f in GameFlavor],
            ["classic_era", "tbc_anniversary", "wow_forever", "legacy_1_12_1", "legacy_2_4_3"],
        )

    def test_content_type_values(self) -> None:
        self.assertEqual(
            {c.value for c in ContentType},
            {
                "accept",
                "progress",
                "complete",
                "gossip",
                "scripted",
                "item",
                "object",
                "narrator",
            },
        )

    def test_job_state_values(self) -> None:
        self.assertEqual(
            [s.value for s in JobState],
            ["pending", "running", "succeeded", "failed", "cancelled", "approved"],
        )

    def test_dynamic_var_policy_values(self) -> None:
        self.assertEqual(
            [p.value for p in DynamicVarPolicy],
            ["strict_neutral", "omit_dynamic", "variant_expand"],
        )

    def test_other_core_enums(self) -> None:
        self.assertEqual(
            [a.value for a in ApprovalStatus],
            ["draft", "needs_review", "approved", "rejected"],
        )
        self.assertEqual([q.value for q in QCStatus], ["pending", "passed", "warning", "failed"])
        self.assertEqual([p.value for p in ProfileStatus], ["draft", "approved", "retired"])
        self.assertEqual(
            [m.value for m in CreationMethod],
            ["voice_design", "contributor_self", "licensed_dataset", "provider_voice"],
        )
        self.assertEqual(
            [s.value for s in AssignmentScope],
            [
                "exact_npc", "named_override", "culture", "archetype", "race_sex_baseline",
                "narrator",
            ],
        )
        self.assertEqual([t.value for t in ModelTask], ["tts", "text", "asr", "codec"])
        self.assertEqual(
            [t.value for t in ModelTier],
            [
                "primary_default",
                "alternative",
                "optional_heavy",
                "text_analysis",
                "archived_reference",
                "testing_mock",
            ],
        )


class TestCanonicalKeys(unittest.TestCase):
    def test_speaker_key_uniqueness_across_flavor_and_entity_type(self) -> None:
        classic_creature = SpeakerKey(GameFlavor.CLASSIC_ERA, "creature", 1001)
        tbc_creature = SpeakerKey(GameFlavor.TBC_ANNIVERSARY, "creature", 1001)
        classic_object = SpeakerKey(GameFlavor.CLASSIC_ERA, "gameobject", 1001)

        self.assertNotEqual(classic_creature, tbc_creature)
        self.assertNotEqual(classic_creature, classic_object)
        self.assertNotEqual(tbc_creature, classic_object)
        self.assertEqual(len({classic_creature, tbc_creature, classic_object}), 3)
        self.assertEqual(classic_creature.as_string(), "classic_era:creature:1001")

    def test_speaker_key_roundtrip_and_normalization(self) -> None:
        key = SpeakerKey("classic_era", " Creature ", 42)  # type: ignore[arg-type]
        self.assertEqual(key.game_flavor, GameFlavor.CLASSIC_ERA)
        self.assertEqual(key.entity_type, "creature")
        raw = key.as_string()
        self.assertEqual(raw, "classic_era:creature:42")
        self.assertEqual(SpeakerKey.from_string(raw), key)

    def test_speaker_key_validation_and_immutability(self) -> None:
        with self.assertRaises(ValueError):
            SpeakerKey(GameFlavor.CLASSIC_ERA, "", 1)
        with self.assertRaises(ValueError):
            SpeakerKey(GameFlavor.CLASSIC_ERA, "bad:type", 1)
        with self.assertRaises(ValueError):
            SpeakerKey(GameFlavor.CLASSIC_ERA, "creature", -5)
        with self.assertRaises(ValueError):
            SpeakerKey.from_string("classic_era:only_two")
        with self.assertRaises(ValueError):
            SpeakerKey.from_string("unknown_flavor:creature:10")

        key = SpeakerKey(GameFlavor.CLASSIC_ERA, "creature", 7)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            key.entity_id = 8  # type: ignore[misc]

    def test_utterance_key_distinguishes_two_npcs_with_identical_text(self) -> None:
        npc_a = SpeakerKey(GameFlavor.CLASSIC_ERA, "creature", 1001)
        npc_b = SpeakerKey(GameFlavor.CLASSIC_ERA, "creature", 1002)

        # Identical greeting ("Well met, traveler.") spoken by two different NPCs
        utt_a = UtteranceKey(
            game_flavor=GameFlavor.CLASSIC_ERA,
            locale="enUS",
            content_type=ContentType.GOSSIP,
            source_identifier="gossip:77",
            speaker_key=npc_a,
        )
        utt_b = UtteranceKey(
            game_flavor=GameFlavor.CLASSIC_ERA,
            locale="enUS",
            content_type=ContentType.GOSSIP,
            source_identifier="gossip:77",
            speaker_key=npc_b,
        )
        self.assertNotEqual(utt_a, utt_b)
        self.assertNotEqual(utt_a.as_string(), utt_b.as_string())

        utt_a_complete = UtteranceKey(
            game_flavor=GameFlavor.CLASSIC_ERA,
            locale="enUS",
            content_type=ContentType.COMPLETE,
            source_identifier="quest:77",
            speaker_key=npc_a,
        )
        self.assertNotEqual(utt_a, utt_a_complete)

    def test_utterance_key_rejects_mismatched_flavor_or_empty_fields(self) -> None:
        tbc_npc = SpeakerKey(GameFlavor.TBC_ANNIVERSARY, "creature", 1001)
        with self.assertRaises(ValueError):
            UtteranceKey(
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                content_type=ContentType.ACCEPT,
                source_identifier="quest:1",
                speaker_key=tbc_npc,
            )
        classic_npc = SpeakerKey(GameFlavor.CLASSIC_ERA, "creature", 1001)
        with self.assertRaises(ValueError):
            UtteranceKey(
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="   ",
                content_type=ContentType.ACCEPT,
                source_identifier="quest:1",
                speaker_key=classic_npc,
            )
        with self.assertRaises(ValueError):
            UtteranceKey(
                game_flavor=GameFlavor.CLASSIC_ERA,
                locale="enUS",
                content_type=ContentType.ACCEPT,
                source_identifier="",
                speaker_key=classic_npc,
            )


class TestHashingAndDataclasses(unittest.TestCase):
    def test_delivery_metadata_is_checked_before_coercion(self) -> None:
        for invalid in (
            {"pace": True}, {"pace": 0}, {"pace": "2"}, {"pace": float("inf")},
            {"energy": -0.5}, {"energy": 1.1}, {"energy": float("nan")},
            {"tags": "angry"}, {"tags": ["brisk", 1]}, {"instruction": None}, {"style": None},
        ):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                DeliveryPlan.from_dict(invalid)
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                DeliveryPlan(**invalid)
        self.assertEqual(
            DeliveryPlan.from_dict({"pace": 1, "energy": 0, "tags": ["calm"]}),
            DeliveryPlan(energy=0, tags=("calm",)),
        )

    def test_timestamp_and_hashing_helpers(self) -> None:
        ts = utc_now_iso()
        self.assertRegex(ts, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

        d1 = {"b": 2, "a": [1, {"y": True, "x": False}]}
        d2 = {"a": [1, {"x": False, "y": True}], "b": 2}
        self.assertEqual(canonical_json(d1), canonical_json(d2))

        self.assertEqual(sha256_text("hello"), sha256_bytes(b"hello"))
        with temp_dir() as tmp:
            sample = tmp / "sample.bin"
            sample.write_bytes(b"deterministic content")
            self.assertEqual(sha256_file(sample), sha256_bytes(b"deterministic content"))

    def test_model_dataclass_roundtrips(self) -> None:
        caps = CapabilitySet(
            voice_cloning=True,
            voice_design=True,
            supported_languages=("enUS", "deDE"),
            native_sample_rate_hz=48000,
            disclosures=("demo_notice",),
        )
        self.assertEqual(CapabilitySet.from_dict(caps.to_dict()), caps)

        plan = DeliveryPlan(
            style="urgent", pace=1.1, energy=0.8, instruction="brisk", tags=("loud",)
        )
        self.assertEqual(DeliveryPlan.from_dict(plan.to_dict()), plan)

        brief = CastingBrief(
            age_band="elderly",
            pitch="low",
            texture="rough",
            pace="slow",
            energy="calm",
            accent_family="highland",
            role="smith",
            confidence=0.85,
            evidence=("quest:101",),
        )
        self.assertEqual(brief.to_dict()["evidence"], ["quest:101"])

        archetype = VoiceArchetype(
            id="dwarf_smith_m",
            display_name="Highland Runesmith",
            race="dwarf",
            sex="male",
            age_band="elderly",
            role="smith",
            pitch="low",
            texture="rough",
            pace="measured",
            accent_family="highland",
            design_prompt="Warm, gravelly elderly highland smith.",
        )
        self.assertEqual(archetype.to_dict()["priority"], 100)

        recipe = ModelRecipe(
            id="demo-tts",
            display_name="Demo TTS",
            task=ModelTask.TTS,
            default_tier=ModelTier.TESTING_MOCK,
            upstream_project="Internal",
            upstream_repo="internal/demo",
            model_identifier="demo/tts",
            license_id="MIT",
            license_url="https://opensource.org/licenses/MIT",
            commercial_allowed=True,
            recommended_dtype="fp16",
            recommended_runtime="python-stdlib",
            vram_estimate_gb=0.0,
            capabilities=caps,
        )
        self.assertEqual(recipe.to_dict()["task"], "tts")

        cfg = ProjectConfig(project_id="p1", name="Test Pack")
        self.assertEqual(cfg.to_dict()["game_flavor"], "classic_era")

        doc = DoctorReport(
            platform_name="Linux",
            python_version="3.14.0",
            python_supported=True,
            sqlite_version="3.46.0",
            ffmpeg_path="/usr/bin/ffmpeg",
            ffprobe_path="/usr/bin/ffprobe",
            ffmpeg_encoders=("pcm_s16le",),
            gpu_status="no_gpu_detected (CPU/mock mode ready)",
            gpu_name=None,
            vram_total_mb=None,
            vram_free_mb=None,
            disk_free_gb=50.0,
            pyside6_available=False,
            keyring_available=False,
            wow_install_candidates=(),
        )
        self.assertEqual(doc.to_dict()["ffmpeg_encoders"], ["pcm_s16le"])


class TestErrorHierarchy(unittest.TestCase):
    def test_exception_inheritance_and_structured_fields(self) -> None:
        self.assertTrue(issubclass(ConfigError, RemakerError))
        self.assertTrue(issubclass(SchemaError, RemakerError))
        self.assertTrue(issubclass(IncompatibleSchemaError, SchemaError))
        self.assertTrue(issubclass(RecipeValidationError, RemakerError))
        self.assertTrue(issubclass(SecurityError, RemakerError))
        self.assertTrue(issubclass(ArchiveSecurityError, SecurityError))
        self.assertTrue(issubclass(ProviderError, RemakerError))
        self.assertTrue(issubclass(WorkerError, ProviderError))
        self.assertTrue(issubclass(InsufficientVramError, WorkerError))
        self.assertTrue(issubclass(TextSchemaValidationError, ProviderError))
        self.assertTrue(issubclass(AudioMasteringError, RemakerError))
        self.assertTrue(issubclass(ExportValidationError, RemakerError))
        self.assertTrue(issubclass(ProvenanceError, RemakerError))

        vram_err = InsufficientVramError(
            "Not enough free VRAM",
            measured_free_mb=4096,
            required_mb=18432,
            safety_margin_mb=1536,
        )
        self.assertEqual(vram_err.code, "E_INSUFFICIENT_VRAM")
        self.assertTrue(vram_err.retryable)
        self.assertEqual(vram_err.details["measured_free_mb"], 4096)

        export_err = ExportValidationError(
            "Validation failed",
            error_codes=("VAL_MISSING_AUDIO_FILE", "VAL_MISSING_DISCLOSURE"),
        )
        self.assertEqual(
            export_err.error_codes,
            ("VAL_MISSING_AUDIO_FILE", "VAL_MISSING_DISCLOSURE"),
        )


if __name__ == "__main__":
    unittest.main()
