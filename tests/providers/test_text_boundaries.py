"""Contract checks shared by HTTP and injected text providers. All responses are invented."""

from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from wow_voice_remaker.domain import ProviderError, SecurityError, TextSchemaValidationError
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal
from wow_voice_remaker.providers.text_openai import (
    OpenAICompatibleTextProvider,
    scope_npc_facts,
    scope_revision_context,
    validate_speech_revision_payload,
)
from wow_voice_remaker.text.llm_reviser import _validate_proposal


def _provider(**options):
    return OpenAICompatibleTextProvider(
        base_url=options.pop("base_url", "http://127.0.0.1:8000"),
        model_id="test",
        max_retries=0,
        **options,
    )


class _Response(io.BytesIO):
    def __init__(self, body: bytes, **headers: str):
        super().__init__(body)
        self.headers = headers


def _complete(**message) -> bytes:
    choice = dict(finish_reason="stop", message={"content": '{"ok":true}', **message})
    return json.dumps({"choices": [choice]}).encode()


class TestTextBoundaries(unittest.TestCase):
    def test_change_items_follow_the_nested_schema_for_both_paths(self):
        for change in (
            {},
            {"before": "a", "after": "b"},
            {"before": "a", "after": "b", "reason": "edit", "extra": "private"},
        ):
            fields = dict(
                spoken_text="b",
                delivery_labels=["steady"],
                changes=[change],
                confidence=0.9,
                evidence=["test"],
            )
            with (
                self.subTest(change=change, path="http"),
                self.assertRaises(TextSchemaValidationError),
            ):
                validate_speech_revision_payload(fields, model_id="test")
            with (
                self.subTest(change=change, path="injected"),
                self.assertRaises(TextSchemaValidationError),
            ):
                _validate_proposal(SpeechRevisionProposal(model_id="test", **fields))

    def test_allow_lists_apply_inside_fact_and_hint_collections(self):
        facts = {
            "name": "The guard",
            "zones": ["Town", {"private": True}],
            "profession": {"api_key": "invented"},
            "role_hint": ["many"],
        }
        hints = [
            {"term": "word", "spoken_form": "sound", "private": "skip"},
            {"term": "other", "private": "skip"},
        ]
        self.assertEqual(scope_npc_facts(facts), {"name": "The guard", "zones": ["Town"]})
        self.assertEqual(
            scope_revision_context({"pronunciation_hints": hints}),
            {"pronunciation_hints": [{"term": "word", "spoken_form": "sound"}]},
        )
        self.assertIn("private", hints[0])

    def test_configuration_rejects_ambiguous_urls_and_string_booleans(self):
        for url in (
            "http://test:secret@localhost",
            "http://localhost/?token=sample",
            "http://localhost#fragment",
            "http://localhost:65536/v1",
            "http://local\\host/v1",
            "http://local\nhost/v1",
            "http://localhost:0",
            "http://localhost:",
        ):
            with self.subTest(url=url), self.assertRaises((ValueError, SecurityError)):
                _provider(base_url=url)
        for option in ("local_only", "allow_local_auth", "use_strict_json_schema"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                _provider(**{option: "false"})

    def test_malformed_envelopes_never_count_as_ready(self):
        for response in (
            _Response(_complete(content='{"ok":false,"ok":true}')),
            _Response(_complete(function_call={"name": "unexpected"})),
            _Response(_complete(diagnostic="byte").replace(b"byte", b"\xff")),
            _Response(_complete(), **{"Content-Length": "9999"}),
            _Response(_complete(), **{"Content-Length": "-4"}),
            _Response(b"[" * 1500 + b"]" * 1500),
        ):
            with (
                self.subTest(response=response),
                patch.object(OpenAICompatibleTextProvider, "_open_request", return_value=response),
            ):
                self.assertFalse(_provider().probe())

    def test_refusals_and_server_errors_do_not_echo_the_source_in_logs(self):
        private_marker = "INVENTED-PRIVATE-UTTERANCE"
        p = _provider()
        server_error = HTTPError(
            "http://localhost",
            422,
            "bad",
            {},
            io.BytesIO(json.dumps({"error": {"message": private_marker}}).encode()),
        )
        for args in (
            {"return_value": _Response(_complete(refusal=private_marker))},
            {"return_value": _Response(_complete(), **{"X-Request-ID": private_marker})},
            {"side_effect": server_error},
        ):
            with self.subTest(args=args), patch.object(p, "_open_request", **args):
                with self.assertLogs(p._logger.name, level="DEBUG") as records:
                    with self.assertRaises(ProviderError) as raised:
                        p.probe(raise_on_error=True)
                self.assertNotIn(private_marker, str(raised.exception))
                self.assertNotIn(private_marker, " ".join(records.output))
