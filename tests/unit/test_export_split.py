"""Dividing a pack keeps quests, shared titles and speakers together in a stable order."""

from __future__ import annotations

import random
import unittest
from dataclasses import replace

from tests.helpers import temp_dir
from tests.unit.test_voiceover_player import ACCEPT, GOSSIP, PROGRESS
from wow_voice_remaker.domain import ExportValidationError
from wow_voice_remaker.export import list_export_adapters
from wow_voice_remaker.export.split import (
    MAX_MODULE_CLIPS,
    is_related_module,
    manifest_part,
    part_spec,
    plan_modules,
)


def _quest(quest_id: int, title: str | None, event=ACCEPT):
    key = f"{event.content_type}_{quest_id}"
    return replace(
        event, quest_id=quest_id, quest_title=title, sound_id=key, lookup_key=key,
        source_text=f"Text of {quest_id}.",
    )


def _gossip(entity_id: int, number: int):
    key = f"gossip_{entity_id}_{number}"
    return replace(
        GOSSIP, entity_id=entity_id, npc_name=f"Guide {entity_id}", sound_id=key,
        lookup_key=key, speaker_key=f"classic_era:creature:{entity_id}", source_text=key,
    )


RECORDS = [
    _quest(5, "First"), _quest(5, "First", PROGRESS), _quest(12, 'The "Lamp"'),
    _quest(700, "Late"), _quest(900, "The 'Lamp'"), _quest(30, None),
    _gossip(100, 1), _gossip(100, 2), _gossip(9, 1),
]


def _ids(modules):
    return [[r.sound_id for r in module] for module in modules]


class ExportSplitTests(unittest.TestCase):
    def test_plan_is_stable_and_keeps_related_lines_together(self) -> None:
        expected = [
            ["accept_5", "progress_5"],
            ["accept_12", "accept_900"],  # The player reads both titles as the same text.
            ["accept_30", "accept_700"],
            ["gossip_9_1"],
            ["gossip_100_1", "gossip_100_2"],
        ]
        for seed in range(5):
            shuffled = random.Random(seed).sample(RECORDS, len(RECORDS))
            self.assertEqual(_ids(plan_modules(shuffled, max_clips=2)), expected)
        self.assertEqual(plan_modules(RECORDS), [RECORDS])
        self.assertEqual(len(plan_modules(RECORDS, max_clips=len(RECORDS))), 1)

    def test_audio_size_limit_uses_the_delivery_files(self) -> None:
        with temp_dir("wvr_split_") as tmp:
            audio = tmp / "clip.mp3"
            audio.write_bytes(b"x" * 100)
            records = [replace(r, artifact_abs_path=audio) for r in RECORDS]
            sizes = [len(m) for m in plan_modules(records, max_audio_bytes=450)]
            self.assertEqual(sizes, [4, 3, 2])
            both = plan_modules(records, max_audio_bytes=450, max_clips=3)
            self.assertLessEqual(max(len(m) for m in both), 3)

    def test_impossible_limits_and_hidden_collisions_fail(self) -> None:
        with self.assertRaisesRegex(ExportValidationError, "Quest 5 .* need 2 clips"):
            plan_modules(RECORDS, max_clips=1)
        with self.assertRaisesRegex(ExportValidationError, "maximum is 99"):
            plan_modules([_quest(i, str(i)) for i in range(1, 102)], max_clips=1)
        for limit in (0, -1):
            with self.assertRaises(ValueError):
                plan_modules(RECORDS, max_clips=limit)
        # Two speakers of one name with the same words would land in different modules.
        clash = [
            replace(_gossip(i, 1), npc_name="Guide", source_text="Hello.") for i in (1, 2)
        ]
        self.assertEqual(len(plan_modules(clash, max_clips=1)), 2)  # Told apart by ID.
        clash = [replace(record, game_flavor="legacy_1_12_1") for record in clash]
        with self.assertRaises(ExportValidationError):
            plan_modules(clash, max_clips=1)

    def test_a_large_pack_is_divided_without_a_limit(self) -> None:
        records = [_quest(i, None) for i in range(1, MAX_MODULE_CLIPS + 2)]
        for limit in (None, MAX_MODULE_CLIPS * 2):
            sizes = [len(m) for m in plan_modules(records, max_clips=limit)]
            self.assertEqual(sizes, [MAX_MODULE_CLIPS, 1])

    def test_parts_have_their_own_addon_names_and_globals(self) -> None:
        for spec in list_export_adapters():
            parts = [part_spec(spec, i, 3) for i in (1, 2, 3)]
            for field in (
                "module_name", "toc_filename", "lookup_table_global",
                "sound_length_table_global", "display_name",
            ):
                self.assertEqual(len({getattr(p, field) for p in (spec, *parts)}), 4)
            for part in parts:
                self.assertIn(part.toc_filename, part.required_files)
                self.assertNotIn(spec.toc_filename, part.required_files)
                self.assertTrue(is_related_module(part.module_name.lower(), spec.module_name))
                self.assertFalse(is_related_module(f"{spec.module_name}_Extra", part.module_name))

    def test_part_record_rejects_impossible_positions(self) -> None:
        good = {"part": 1, "parts": 2, "exported_count": 5}
        self.assertEqual(manifest_part({"module_set": good}).to_dict(), good)
        self.assertIsNone(manifest_part({}))
        for change in (
            {"part": 3}, {"part": 0}, {"parts": 1}, {"parts": 100}, {"part": True},
            {"exported_count": 1}, {"extra": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifest_part({"module_set": {**good, **change}})
        with self.assertRaises(ValueError):
            manifest_part({"module_set": None})


if __name__ == "__main__":
    unittest.main()
