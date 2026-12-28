"""Regression cases for data-only Lua input and JSON provenance."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

from tests.helpers import temp_dir
from wow_voice_remaker.corpus import (
    LuaParseError,
    LuaParserLimits,
    parse_lua_assignments,
    parse_lua_file,
    parse_lua_value,
)
from wow_voice_remaker.domain import sha256_bytes
from wow_voice_remaker.services import StudioService


class LuaDataTests(unittest.TestCase):
    def test_hex_literal_at_end_of_file_terminates(self) -> None:
        # Keep a regression from hanging the entire test runner.
        result = subprocess.run(
            [sys.executable, "-c", (
                "from wow_voice_remaker.corpus import parse_lua_assignments as parse\n"
                "print(parse('x = 0x2a')['x'])\n"
                "try: parse('x = 0x')\n"
                "except Exception as exc: print(type(exc).__name__)\n"
            )],
            capture_output=True, text=True, timeout=5, check=True,
        )
        self.assertEqual(result.stdout.splitlines(), ["42", "LuaParseError"])

    def test_byte_escapes_combine_into_utf8_and_preserve_raw_unicode(self) -> None:
        self.assertEqual(
            parse_lua_value(r'"F\195\188r die K\xC3\xB6nigin \u{2713} – Grüße"'),
            "Für die Königin ✓ – Grüße",
        )
        self.assertEqual(parse_lua_value(r'"\65\066\x43"'), "ABC")

    def test_invalid_unicode_and_unrepresentable_numbers_fail_during_parsing(self) -> None:
        for literal in (r'"\u{D800}"', r'"\xFF"', r'"\²"', "1e999", "0x" + "F" * 4000 + " "):
            with self.subTest(literal=literal[:12]), self.assertRaises(LuaParseError):
                parse_lua_value(literal)

    def test_update_with_nil_drops_a_previous_lua_table_field(self) -> None:
        self.assertEqual(parse_lua_value("{foo='old', foo=nil}"), {})
        self.assertEqual(parse_lua_value("{5, [1]=nil, 6}"), {2: 6})
        self.assertEqual(parse_lua_value("{[1]=7, nil, 'b'}"), {2: "b"})
        self.assertEqual(parse_lua_value("{nil, 'b'}"), [None, "b"])
        self.assertEqual(parse_lua_assignments("x={5, [1]=6}"), {"x": {1: 6}})

    def test_numeric_and_boolean_keys_never_silently_overwrite_each_other(self) -> None:
        with self.assertRaises(LuaParseError):
            parse_lua_value("{[true]='flag', [1]='first'}")
        self.assertEqual(parse_lua_value("{[true]='x', [1]='y', [true]=nil}"), {1: "y"})

    def test_savedvariables_and_questie_keep_mixed_key_payloads(self) -> None:
        with temp_dir("studio-lua-") as root:
            for index, (adapter, variable) in enumerate((
                ("savedvariables_lua", "VoiceOverDiscoveryDB"),
                ("questie_lua", "QuestieSupplementDB"),
            )):
                with self.subTest(adapter=adapter), StudioService.init_project(
                    root / str(index)
                ) as studio:
                    path = root / f"{index}.lua"
                    raw = (variable + " = {\r\n" + r"""
                        meta = { clientBuild = "1", other = { [1]="a", key="b" } },
                        npcs = {{ entityId = 87, id = 87, name = "Guide" }},
                        utterances = {{
                            entityId = 87, contentType = "gossip",
                            text = "F\195\188r dich.",
                            extra = { "positional", language="deDE" },
                            collisions = { [1]="number", ["1"]="word" },
                        }},
                    }""").encode("utf-8-sig")
                    path.write_bytes(raw)
                    with self.assertRaises(LuaParseError):
                        parse_lua_file(path, limits=LuaParserLimits(max_bytes=len(raw) - 1))
                    info = studio.apply_corpus(adapter, path)
                    self.assertEqual(info.utterances_inserted, 1)
                    row = studio.db.fetchone("SELECT source_text, raw_payload_json FROM utterance")
                    self.assertEqual(row["source_text"], "Für dich.")
                    entry = json.loads(row["raw_payload_json"])["entry"]
                    self.assertEqual(entry["extra"], {"1": "positional", "language": "deDE"})
                    self.assertEqual(
                        entry["collisions"]["__lua_entries__"], [[1, "number"], ["1", "word"]]
                    )
                    self.assertEqual(studio.list_sources()[0]["import_sha256"], sha256_bytes(raw))
