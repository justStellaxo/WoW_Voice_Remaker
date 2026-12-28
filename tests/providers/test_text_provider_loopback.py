"""Layer 3 tests for OpenAICompatibleTextProvider, LoopbackMockLLMServer, and MockTextProvider."""

from __future__ import annotations

import json
import logging
import os
import unittest
import uuid
from unittest import mock

from wow_voice_remaker.domain import (
    ApprovalStatus,
    CastingBrief,
    InsufficientVramError,
    ProviderError,
    SecurityError,
    TextSchemaValidationError,
)
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal, TextProvider
from wow_voice_remaker.providers.mock_text import LoopbackMockLLMServer, MockTextProvider
from wow_voice_remaker.providers.text_openai import (
    DEFAULT_CONTEXT_TOKENS,
    MAX_OPT_IN_CONTEXT_TOKENS,
    ContextBudgetConfig,
    ContextBudgetExceededError,
    OpenAICompatibleTextProvider,
    check_long_context_vram_budget,
    estimate_long_context_vram_mb,
    is_loopback_host,
    requires_human_review,
    revision_status_for_confidence,
    validate_casting_brief_payload,
)
from wow_voice_remaker.security.secrets import LogRedactor, MemorySecretStore
from wow_voice_remaker.workers.gpu_probe import MockGpuProbe


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class TestTextProviderLoopback(unittest.TestCase):
    def test_1_structured_casting_brief_and_scoped_payload(self) -> None:
        with LoopbackMockLLMServer(
            mode="valid",
            expected_project="wowvoice",
            require_strict_json_schema=True,
        ) as server:
            self.assertEqual(server.host, "127.0.0.1")
            self.assertGreater(server.port, 0)

            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                timeout_s=5.0,
            )
            self.assertIsInstance(provider, TextProvider)
            self.assertEqual(provider.project_id, "wowvoice")
            self.assertTrue(provider.use_strict_json_schema)
            self.assertEqual(provider.max_tokens, 2048)

            factual_npc = {
                "name": "Marshal Aldric Stonehelm",
                "subname": "Garrison Commander",
                "race": "Human",
                "sex": "male",
                "faction": "Ironridge Guard",
                "rank": "commander",
                "zones": ["Ironridge Keep"],
                # Private / forbidden fields that must NOT be sent to LLM:
                "api_key": "sk-should-never-be-sent-9999",
                "root_path": "/home/private/secret-workspace",
                "raw_payload": {"internal_db_id": 999},
            }
            factual_snapshot = dict(factual_npc)

            brief = provider.infer_casting_brief(factual_npc)
            self.assertIsInstance(brief, CastingBrief)
            self.assertEqual(factual_npc, factual_snapshot)
            self.assertGreaterEqual(brief.confidence, 0.75)
            self.assertTrue(len(brief.evidence) > 0)
            self.assertEqual(brief.role, "military_commander")

            # Verify strict json_schema, headers, stateless single-turn, and scoped facts
            self.assertEqual(len(server.recorded_requests), 1)
            rec = server.recorded_requests[0]
            self.assertEqual(rec.path, "/v1/chat/completions")
            self.assertEqual(rec.headers.get("x-project"), "wowvoice")
            req_id = rec.headers.get("x-request-id")
            self.assertIsNotNone(req_id)
            parsed_uuid = uuid.UUID(str(req_id))
            self.assertEqual(parsed_uuid.version, 4)

            self.assertNotIn("sk-should-never-be-sent-9999", rec.raw_body)
            self.assertNotIn("/home/private/secret-workspace", rec.raw_body)
            self.assertNotIn("raw_payload", rec.raw_body)
            assert rec.json_body is not None
            self.assertIs(rec.json_body["stream"], False)
            self.assertEqual(rec.json_body["n"], 1)
            self.assertEqual(rec.json_body["max_tokens"], 2048)
            self.assertEqual(len(rec.json_body["messages"]), 2)

            resp_fmt = rec.json_body["response_format"]
            self.assertEqual(resp_fmt["type"], "json_schema")
            self.assertEqual(resp_fmt["json_schema"]["name"], "casting_brief")
            self.assertIs(resp_fmt["json_schema"]["strict"], True)
            self.assertIs(resp_fmt["json_schema"]["schema"]["additionalProperties"], False)

            user_msg = json.loads(rec.json_body["messages"][-1]["content"])
            self.assertEqual(user_msg["task"], "casting_brief")
            self.assertEqual(user_msg["npc_facts"]["name"], "Marshal Aldric Stonehelm")

    def test_2_structured_speech_revision_preserves_source_text(self) -> None:
        with LoopbackMockLLMServer(
            mode="valid",
            expected_project="wowvoice",
            require_strict_json_schema=True,
        ) as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
            )
            source_text = "Hurry, $N! Bring 3x Iron Ore to Capt. Aldric."
            deterministic_text = "Hurry, adventurer! Bring 3 Iron Ore to Captain Aldric."

            proposal = provider.propose_speech_revision(
                source_text=source_text,
                deterministic_text=deterministic_text,
                context_facts={
                    "npc_name": "Marshal Aldric",
                    "content_type": "accept",
                    "secret_token": "must-be-stripped",
                },
            )
            self.assertIsInstance(proposal, SpeechRevisionProposal)
            self.assertEqual(proposal.model_id, "glimmer-local")
            self.assertIn("adventurer", proposal.spoken_text)
            self.assertIn("urgent", proposal.delivery_labels)
            self.assertGreaterEqual(proposal.confidence, 0.75)
            self.assertTrue(len(proposal.evidence) > 0)
            self.assertNotIn("must-be-stripped", server.recorded_requests[0].raw_body)

            assert server.recorded_requests[0].json_body is not None
            resp_fmt = server.recorded_requests[0].json_body["response_format"]
            self.assertEqual(resp_fmt["type"], "json_schema")
            self.assertEqual(resp_fmt["json_schema"]["name"], "speech_revision_proposal")
            self.assertIs(resp_fmt["json_schema"]["strict"], True)
            schema = resp_fmt["json_schema"]["schema"]
            self.assertIs(schema["additionalProperties"], False)
            self.assertIs(schema["properties"]["changes"]["items"]["additionalProperties"], False)

    def test_3_low_confidence_forces_needs_review(self) -> None:
        with LoopbackMockLLMServer(mode="low_confidence") as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="qwen3.8-27b",
            )
            proposal = provider.propose_speech_revision(
                source_text="Step lightly in the marsh.",
                deterministic_text="Step lightly in the marsh.",
                context_facts={"content_type": "gossip"},
            )
            self.assertLess(proposal.confidence, 0.75)
            self.assertTrue(requires_human_review(proposal.confidence))
            self.assertEqual(
                revision_status_for_confidence(proposal.confidence),
                ApprovalStatus.NEEDS_REVIEW,
            )

    def test_4_malformed_json_missing_evidence_and_forbidden_fields_rejected(self) -> None:
        with LoopbackMockLLMServer(mode="malformed_json") as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="qwen3.8-27b",
                max_retries=0,
            )
            with self.assertRaises(TextSchemaValidationError):
                provider.infer_casting_brief({"name": "Archivist Lyra"})

            server.set_mode("missing_evidence")
            with self.assertRaises(TextSchemaValidationError):
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            with self.assertRaises(TextSchemaValidationError):
                provider.propose_speech_revision(
                    source_text="Read the ledger.",
                    deterministic_text="Read the ledger.",
                    context_facts={},
                )

            server.set_mode("forbidden_fields")
            with self.assertRaises(TextSchemaValidationError):
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            with self.assertRaises(TextSchemaValidationError):
                provider.propose_speech_revision(
                    source_text="Read the ledger.",
                    deterministic_text="Read the ledger.",
                    context_facts={},
                )

        # Direct validator range checks
        valid_dict = {
            "age_band": "adult",
            "pitch": "low",
            "texture": "rough",
            "pace": "measured",
            "energy": "restrained",
            "accent_family": "fantasy_highland",
            "role": "military_commander",
            "confidence": 1.25,  # invalid > 1.0
            "evidence": ["npc.subname"],
        }
        with self.assertRaises(TextSchemaValidationError):
            validate_casting_brief_payload(valid_dict)

        bool_conf = dict(valid_dict, confidence=True)
        with self.assertRaises(TextSchemaValidationError):
            validate_casting_brief_payload(bool_conf)

        empty_ev = dict(valid_dict, confidence=0.8, evidence=[])
        with self.assertRaises(TextSchemaValidationError):
            validate_casting_brief_payload(empty_ev)

    def test_5_http_503_retry_and_timeout_handling(self) -> None:
        logger = logging.getLogger("test.text_openai.retry")
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        handler = _ListLogHandler()
        logger.addHandler(handler)
        try:
            with LoopbackMockLLMServer(mode="http_503_then_ok", fail_503_count=2) as server:
                provider = OpenAICompatibleTextProvider(
                    base_url=server.base_url,
                    model_id="qwen3.8-27b",
                    timeout_s=2.0,
                    max_retries=2,
                    retry_backoff_s=0.01,
                    logger=logger,
                )
                brief = provider.infer_casting_brief({"name": "Runesmith Borin", "race": "Dwarf"})
                self.assertIsInstance(brief, CastingBrief)
                self.assertEqual(len(server.recorded_requests), 3)

                # Timeout scenario fails cleanly without hanging
                server.clear_recorded_requests()
                server.set_mode("timeout", timeout_delay_s=1.5)
                fast_timeout_provider = OpenAICompatibleTextProvider(
                    base_url=server.base_url,
                    model_id="qwen3.8-27b",
                    timeout_s=0.12,
                    max_retries=1,
                    retry_backoff_s=0.01,
                    logger=logger,
                )
                with self.assertRaises(ProviderError):
                    fast_timeout_provider.infer_casting_brief({"name": "Runesmith Borin"})
                self.assertEqual(len(server.recorded_requests), 2)
                self.assertGreaterEqual(len(handler.messages), 4)
        finally:
            logger.removeHandler(handler)

    def test_6_secret_redaction_and_local_auth_opt_in(self) -> None:
        secret_token = "sk-loopback-secret-key-987654321"
        store = MemorySecretStore({"text_api_key": secret_token})
        redactor = LogRedactor()

        logger = logging.getLogger("test.text_openai.redaction")
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        handler = _ListLogHandler()
        logger.addHandler(handler)

        try:
            with LoopbackMockLLMServer(mode="valid") as server:
                # Default allow_local_auth=False NEVER sends API keys to loopback endpoints
                with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-cloud-ambient-99999999"}):
                    default_provider = OpenAICompatibleTextProvider(
                        base_url=server.base_url,
                        model_id="glimmer-local",
                        secret_store=store,
                        secret_key="text_api_key",
                        redactor=redactor,
                        logger=logger,
                    )
                    default_provider.infer_casting_brief({"name": "Sentinel Thalor"})
                    self.assertNotIn("authorization", server.recorded_requests[0].headers)

                # Explicit allow_local_auth=True sends configured bearer token and redacts logs
                server.clear_recorded_requests()
                server.set_mode("http_503_then_ok", fail_503_count=1)
                auth_provider = OpenAICompatibleTextProvider(
                    base_url=server.base_url,
                    model_id="glimmer-local",
                    allow_local_auth=True,
                    secret_store=store,
                    secret_key="text_api_key",
                    max_retries=1,
                    retry_backoff_s=0.01,
                    redactor=redactor,
                    logger=logger,
                )
                brief = auth_provider.infer_casting_brief({"name": "Sentinel Thalor"})
                self.assertIsInstance(brief, CastingBrief)

                self.assertEqual(
                    server.recorded_requests[0].headers.get("authorization"),
                    f"Bearer {secret_token}",
                )

                self.assertTrue(len(handler.messages) > 0)
                combined_logs = "\n".join(handler.messages)
                self.assertNotIn(secret_token, combined_logs)
                self.assertNotIn("sk-cloud-ambient-99999999", combined_logs)
                self.assertIn("[REDACTED", combined_logs)
        finally:
            logger.removeHandler(handler)

    def test_7_probe_pass_and_fail_modes(self) -> None:
        with LoopbackMockLLMServer(
            mode="valid",
            expected_project="wowvoice",
            require_strict_json_schema=True,
        ) as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                max_retries=0,
            )
            self.assertTrue(provider.probe())
            self.assertEqual(len(server.recorded_requests), 1)
            rec = server.recorded_requests[0]
            assert rec.json_body is not None
            self.assertEqual(rec.json_body["response_format"]["type"], "json_schema")
            self.assertEqual(rec.json_body["response_format"]["json_schema"]["name"], "probe")
            self.assertIs(rec.json_body["response_format"]["json_schema"]["strict"], True)
            self.assertIs(
                rec.json_body["response_format"]["json_schema"]["schema"]["additionalProperties"],
                False,
            )
            self.assertEqual(rec.headers.get("x-project"), "wowvoice")

            for fail_mode in (
                "probe_false",
                "unsupported_schema",
                "model_unavailable",
                "malformed_json",
                "forbidden_fields",
                "finish_reason_length",
                "mismatched_request_id",
            ):
                with self.subTest(mode=fail_mode):
                    server.set_mode(fail_mode)
                    self.assertFalse(provider.probe())

            server.set_mode("unsupported_schema")
            with self.assertRaises(TextSchemaValidationError):
                provider.probe(raise_on_error=True)

    def test_8_request_id_echo_mismatch_and_project_isolation_headers(self) -> None:
        with LoopbackMockLLMServer(
            mode="valid",
            expected_project="wowvoice",
            echo_request_id=True,
        ) as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                project_id="wowvoice",
                max_retries=2,
                retry_backoff_s=0.01,
            )
            provider.infer_casting_brief({"name": "Quartermaster Galen"})
            provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(len(server.recorded_requests), 2)
            req_id_1 = server.recorded_requests[0].headers["x-request-id"]
            req_id_2 = server.recorded_requests[1].headers["x-request-id"]
            self.assertNotEqual(req_id_1, req_id_2)

            # Server omitting X-Request-ID still succeeds
            server.set_mode("valid", echo_request_id=False)
            self.assertTrue(provider.probe())

            # Mismatched X-Request-ID is rejected immediately without retries
            server.clear_recorded_requests()
            server.set_mode("mismatched_request_id", echo_request_id=True)
            with self.assertRaises(ProviderError) as ctx:
                provider.infer_casting_brief({"name": "Quartermaster Galen"})
            self.assertIn("request_id_mismatch", str(ctx.exception))
            self.assertEqual(len(server.recorded_requests), 1)

            # Wrong X-Project rejected by isolated server (403 non-retryable)
            server.clear_recorded_requests()
            server.set_mode("valid", expected_project="wowvoice")
            wrong_proj = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                project_id="other_project",
                max_retries=2,
            )
            with self.assertRaises(ProviderError):
                wrong_proj.infer_casting_brief({"name": "Quartermaster Galen"})
            self.assertEqual(len(server.recorded_requests), 1)

    def test_9_finish_reason_refusal_and_response_size_cap(self) -> None:
        with LoopbackMockLLMServer(mode="finish_reason_length") as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                max_retries=2,
                retry_backoff_s=0.01,
            )
            for reject_mode in (
                "finish_reason_length",
                "finish_reason_content_filter",
                "finish_reason_tool_calls",
                "refusal",
            ):
                with self.subTest(mode=reject_mode):
                    server.clear_recorded_requests()
                    server.set_mode(reject_mode)
                    with self.assertRaises(TextSchemaValidationError):
                        provider.infer_casting_brief({"name": "Marshal Aldric"})
                    # Never retry or partially adopt truncated/refused completions
                    self.assertEqual(len(server.recorded_requests), 1)

            # Response size cap rejects oversized responses without retries
            server.clear_recorded_requests()
            server.set_mode("oversized_response")
            with self.assertRaises(ProviderError) as size_ctx:
                provider.infer_casting_brief({"name": "Marshal Aldric"})
            self.assertIn("response_too_large", str(size_ctx.exception))
            self.assertEqual(len(server.recorded_requests), 1)

            # Custom small max_response_bytes also enforced
            server.clear_recorded_requests()
            server.set_mode("valid")
            tiny_cap = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                max_response_bytes=32,
                max_retries=0,
            )
            with self.assertRaises(ProviderError) as tiny_ctx:
                tiny_cap.infer_casting_brief({"name": "Marshal Aldric"})
            self.assertIn("response_too_large", str(tiny_ctx.exception))

    def test_10_standardized_error_codes_422_413_429_503_504(self) -> None:
        with LoopbackMockLLMServer(mode="unsupported_schema") as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                max_retries=2,
                retry_backoff_s=0.005,
            )

            # 422 unsupported_schema -> non-retryable TextSchemaValidationError (1 attempt)
            server.clear_recorded_requests()
            with self.assertRaises(TextSchemaValidationError) as ctx_422:
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(getattr(ctx_422.exception, "error_code", None), "unsupported_schema")
            self.assertEqual(getattr(ctx_422.exception, "http_status", None), 422)
            self.assertIs(getattr(ctx_422.exception, "retryable", True), False)
            self.assertEqual(len(server.recorded_requests), 1)

            # Server rejecting non-strict json_object when strict schema is required
            server.clear_recorded_requests()
            server.set_mode("valid", require_strict_json_schema=True)
            non_strict = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                use_strict_json_schema=False,
                max_retries=1,
            )
            with self.assertRaises(TextSchemaValidationError):
                non_strict.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(len(server.recorded_requests), 1)

            # 413 context_length_exceeded -> non-retryable ContextBudgetExceededError (1 attempt)
            server.clear_recorded_requests()
            server.set_mode("context_length_exceeded", require_strict_json_schema=False)
            with self.assertRaises(ContextBudgetExceededError) as ctx_413:
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertIsInstance(ctx_413.exception, ProviderError)
            self.assertEqual(ctx_413.exception.error_code, "context_length_exceeded")
            self.assertEqual(ctx_413.exception.http_status, 413)
            self.assertIs(ctx_413.exception.retryable, False)
            self.assertEqual(len(server.recorded_requests), 1)

            # 429 busy -> retryable ProviderError (3 attempts = 1 + 2 retries)
            server.clear_recorded_requests()
            server.set_mode("busy")
            with self.assertRaises(ProviderError) as ctx_429:
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(getattr(ctx_429.exception, "error_code", None), "busy")
            self.assertEqual(getattr(ctx_429.exception, "http_status", None), 429)
            self.assertIs(getattr(ctx_429.exception, "retryable", False), True)
            self.assertEqual(len(server.recorded_requests), 3)

            # 429 busy_then_ok recovers cleanly within bounded retries
            server.clear_recorded_requests()
            server.set_mode("busy_then_ok", fail_503_count=2)
            brief = provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertIsInstance(brief, CastingBrief)
            self.assertEqual(len(server.recorded_requests), 3)

            # 503 model_unavailable -> retryable ProviderError (3 attempts)
            server.clear_recorded_requests()
            server.set_mode("model_unavailable")
            with self.assertRaises(ProviderError) as ctx_503:
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(getattr(ctx_503.exception, "error_code", None), "model_unavailable")
            self.assertEqual(getattr(ctx_503.exception, "http_status", None), 503)
            self.assertIs(getattr(ctx_503.exception, "retryable", False), True)
            self.assertEqual(len(server.recorded_requests), 3)

            # 504 timeout -> retryable ProviderError (3 attempts)
            server.clear_recorded_requests()
            server.set_mode("gateway_timeout")
            with self.assertRaises(ProviderError) as ctx_504:
                provider.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(getattr(ctx_504.exception, "error_code", None), "timeout")
            self.assertEqual(getattr(ctx_504.exception, "http_status", None), 504)
            self.assertIs(getattr(ctx_504.exception, "retryable", False), True)
            self.assertEqual(len(server.recorded_requests), 3)

    def test_11_local_only_loopback_proxy_and_redirect_safety(self) -> None:
        self.assertTrue(is_loopback_host("127.0.0.1"))
        self.assertTrue(is_loopback_host("localhost"))
        self.assertTrue(is_loopback_host("LOCALHOST."))
        self.assertTrue(is_loopback_host("::1"))
        self.assertFalse(is_loopback_host("0.0.0.0"))
        self.assertFalse(is_loopback_host("192.168.1.50"))
        self.assertFalse(is_loopback_host("api.openai.com"))
        self.assertFalse(is_loopback_host("localhost.example.com"))

        # Allowed loopback URLs when local_only=True
        for ok_url in (
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://[::1]:8000",
        ):
            provider = OpenAICompatibleTextProvider(
                base_url=ok_url,
                model_id="glimmer-local",
                local_only=True,
            )
            self.assertTrue(provider.local_only)

        # Rejected non-loopback URLs when local_only=True (default)
        for bad_url in (
            "https://api.openai.com",
            "http://192.168.1.100:8000",
            "http://0.0.0.0:8000",
            "http://10.0.0.5:8080",
            "http://example.com/v1",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(SecurityError):
                    OpenAICompatibleTextProvider(
                        base_url=bad_url,
                        model_id="glimmer-local",
                    )

        # local_only=False permits constructing remote client explicitly
        remote = OpenAICompatibleTextProvider(
            base_url="https://api.example.invalid",
            model_id="remote-text",
            local_only=False,
        )
        self.assertFalse(remote.local_only)

        # System HTTP proxies are bypassed on loopback; redirects are rejected
        with LoopbackMockLLMServer(mode="valid") as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                local_only=True,
                max_retries=0,
            )
            with mock.patch.dict(
                os.environ,
                {
                    "HTTP_PROXY": "http://198.51.100.1:9999",
                    "http_proxy": "http://198.51.100.1:9999",
                    "HTTPS_PROXY": "http://198.51.100.1:9999",
                },
            ):
                self.assertTrue(provider.probe())

            server.set_mode("redirect")
            with self.assertRaises(SecurityError):
                provider.infer_casting_brief({"name": "Scout Mira"})

    def test_12_default_32k_context_budget_rejects_oversized_without_truncation(self) -> None:
        default_cfg = ContextBudgetConfig()
        self.assertEqual(default_cfg.target_context_tokens, DEFAULT_CONTEXT_TOKENS)
        self.assertEqual(default_cfg.target_context_tokens, 32768)
        self.assertFalse(default_cfg.allow_long_context_512k)
        self.assertEqual(default_cfg.output_reserve_tokens, 2048)

        with self.assertRaises(ValueError):
            ContextBudgetConfig(
                target_context_tokens=MAX_OPT_IN_CONTEXT_TOKENS + 1,
                allow_long_context_512k=True,
            )

        oversized_text = "adventurer " * 25_000  # ~275 KB -> well above 32K tokens
        with LoopbackMockLLMServer(mode="valid") as server:
            provider = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
            )
            with self.assertRaises(ContextBudgetExceededError) as ctx:
                provider.propose_speech_revision(
                    source_text=oversized_text,
                    deterministic_text=oversized_text,
                    context_facts={"content_type": "accept"},
                )
            self.assertEqual(ctx.exception.max_context_tokens, 32768)
            self.assertGreater(ctx.exception.estimated_tokens or 0, 32768)
            # Zero HTTP requests sent: oversized input rejected upfront, never truncated
            self.assertEqual(len(server.recorded_requests), 0)

            # Target > 32K without explicit opt-in is also rejected upfront
            no_opt_in = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                context_budget=ContextBudgetConfig(
                    target_context_tokens=MAX_OPT_IN_CONTEXT_TOKENS,
                    allow_long_context_512k=False,
                ),
                gpu_probe=MockGpuProbe(vram_total_mb=81_920, vram_used_mb=1_024),
            )
            with self.assertRaises(ContextBudgetExceededError):
                no_opt_in.infer_casting_brief({"name": "Archivist Lyra"})
            self.assertEqual(len(server.recorded_requests), 0)

    def test_13_opt_in_512k_long_context_vram_gate(self) -> None:
        # Verify itemized VRAM estimate accounts for every module & scaling component
        base_512k = estimate_long_context_vram_mb(
            MAX_OPT_IN_CONTEXT_TOKENS,
            base_model_mb=18_432,
            vision_enabled=False,
            assistant_enabled=False,
            safety_margin_mb=1_536,
        )
        full_512k = estimate_long_context_vram_mb(
            MAX_OPT_IN_CONTEXT_TOKENS,
            base_model_mb=18_432,
            vision_enabled=True,
            assistant_enabled=True,
            safety_margin_mb=1_536,
        )
        self.assertGreater(base_512k.kv_cache_mb, 0)
        self.assertGreater(base_512k.prefill_activations_mb, 0)
        self.assertGreater(base_512k.output_reserve_mb, 0)
        self.assertEqual(base_512k.vision_module_mb, 0)
        self.assertEqual(base_512k.assistant_module_mb, 0)
        self.assertGreater(full_512k.vision_module_mb, 0)
        self.assertGreater(full_512k.assistant_module_mb, 0)
        self.assertGreater(
            full_512k.total_required_with_margin_mb,
            base_512k.total_required_with_margin_mb,
        )
        # Never assume 32 GB VRAM is enough for 512K
        self.assertGreater(base_512k.total_required_with_margin_mb, 32_768)

        # Direct gate rejections: missing probe, unavailable GPU, 24 GB GPU, 32 GB GPU
        with self.assertRaises(InsufficientVramError):
            check_long_context_vram_budget(None, MAX_OPT_IN_CONTEXT_TOKENS)

        with self.assertRaises(InsufficientVramError):
            check_long_context_vram_budget(
                MockGpuProbe(available=False), MAX_OPT_IN_CONTEXT_TOKENS
            )

        probe_24gb = MockGpuProbe(
            gpu_name="24GB Test GPU", vram_total_mb=24_576, vram_used_mb=512
        )
        with self.assertRaises(InsufficientVramError):
            check_long_context_vram_budget(probe_24gb, MAX_OPT_IN_CONTEXT_TOKENS)

        probe_32gb = MockGpuProbe(
            gpu_name="32GB Test GPU", vram_total_mb=32_768, vram_used_mb=512
        )
        with self.assertRaises(InsufficientVramError):
            check_long_context_vram_budget(probe_32gb, MAX_OPT_IN_CONTEXT_TOKENS)

        # 42 GB free passes base 512K, but fails when vision + DFlash-2 assistant are enabled
        probe_42gb = MockGpuProbe(
            gpu_name="42GB Test GPU", vram_total_mb=43_008, vram_used_mb=512
        )
        ok_base = check_long_context_vram_budget(
            probe_42gb,
            MAX_OPT_IN_CONTEXT_TOKENS,
            18_432,
            False,
            False,
            1_536,
        )
        self.assertEqual(ok_base.target_context_tokens, MAX_OPT_IN_CONTEXT_TOKENS)
        with self.assertRaises(InsufficientVramError):
            check_long_context_vram_budget(
                probe_42gb,
                MAX_OPT_IN_CONTEXT_TOKENS,
                18_432,
                True,
                True,
                1_536,
            )

        # End-to-end provider with >32K payload: rejected on 32 GB, succeeds on 48 GB free VRAM
        long_text = "Chronicle entry for Osthaven watch. " * 2_200  # ~79 KB (~53K total tokens)
        with LoopbackMockLLMServer(mode="valid", require_strict_json_schema=True) as server:
            budget_512k_full = ContextBudgetConfig(
                target_context_tokens=MAX_OPT_IN_CONTEXT_TOKENS,
                allow_long_context_512k=True,
                base_model_mb=18_432,
                vision_enabled=True,
                assistant_enabled=True,
                safety_margin_mb=1_536,
            )

            rejected_32gb = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                context_budget=budget_512k_full,
                gpu_probe=probe_32gb,
            )
            with self.assertRaises(InsufficientVramError):
                rejected_32gb.propose_speech_revision(
                    source_text=long_text,
                    deterministic_text=long_text,
                    context_facts={"content_type": "gossip"},
                )
            self.assertEqual(len(server.recorded_requests), 0)

            probe_48gb = MockGpuProbe(
                gpu_name="48GB Workstation GPU",
                vram_total_mb=49_152,
                vram_used_mb=512,
            )
            accepted_48gb = OpenAICompatibleTextProvider(
                base_url=server.base_url,
                model_id="glimmer-local",
                context_budget=budget_512k_full,
                gpu_probe=probe_48gb,
            )
            proposal = accepted_48gb.propose_speech_revision(
                source_text=long_text,
                deterministic_text=long_text,
                context_facts={"content_type": "gossip"},
            )
            self.assertIsInstance(proposal, SpeechRevisionProposal)
            self.assertEqual(len(server.recorded_requests), 1)
            self.assertGreaterEqual(probe_48gb.sample_count, 1)
            # Confirm full payload reached server without silent truncation
            assert server.recorded_requests[0].json_body is not None
            sent_user = json.loads(server.recorded_requests[0].json_body["messages"][-1]["content"])
            self.assertEqual(sent_user["source_text"], long_text)

    def test_in_process_mock_text_provider_modes(self) -> None:
        mock_provider = MockTextProvider(mode="valid")
        self.assertIsInstance(mock_provider, TextProvider)
        self.assertTrue(mock_provider.probe())

        brief = mock_provider.infer_casting_brief(
            {"name": "Apothecary Selene", "race": "Undead", "sex": "female"}
        )
        self.assertEqual(brief.role, "apothecary")
        self.assertGreaterEqual(brief.confidence, 0.75)

        mock_provider.set_mode("low_confidence")
        self.assertTrue(mock_provider.probe())
        rev = mock_provider.propose_speech_revision(
            source_text="Gather nightshade petals.",
            deterministic_text="Gather nightshade petals.",
            context_facts={"content_type": "accept"},
        )
        self.assertTrue(requires_human_review(rev.confidence))

        mock_provider.set_mode("probe_false")
        self.assertFalse(mock_provider.probe())

        for bad_mode in ("missing_evidence", "forbidden_fields", "malformed_json"):
            mock_provider.set_mode(bad_mode)
            self.assertFalse(mock_provider.probe())
            with self.assertRaises(TextSchemaValidationError):
                mock_provider.infer_casting_brief({"name": "Test NPC"})
            with self.assertRaises(TextSchemaValidationError):
                mock_provider.propose_speech_revision(
                    source_text="Hello.",
                    deterministic_text="Hello.",
                    context_facts={},
                )


if __name__ == "__main__":
    unittest.main()
