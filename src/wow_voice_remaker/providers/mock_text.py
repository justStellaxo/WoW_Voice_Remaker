"""Deterministic MockTextProvider and loopback-only OpenAI-compatible test HTTP server."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from wow_voice_remaker.domain import CastingBrief
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal
from wow_voice_remaker.providers.text_openai import (
    scope_npc_facts,
    scope_revision_context,
    validate_casting_brief_payload,
    validate_speech_revision_payload,
)

VALID_MOCK_TEXT_MODES: frozenset[str] = frozenset(
    {
        "valid",
        "low_confidence",
        "malformed_json",
        "missing_evidence",
        "forbidden_fields",
        "http_503_then_ok",
        "busy_then_ok",
        "timeout",
        "unsupported_schema",
        "context_length_exceeded",
        "busy",
        "model_unavailable",
        "gateway_timeout",
        "finish_reason_length",
        "finish_reason_content_filter",
        "finish_reason_tool_calls",
        "refusal",
        "mismatched_request_id",
        "probe_false",
        "oversized_response",
        "redirect",
    }
)


def _validate_strict_schema_node(schema: Any, *, path: str = "schema") -> str | None:
    if not isinstance(schema, dict):
        return f"{path} must be a JSON object"
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            return f"{path} must set additionalProperties=false"
        props = schema.get("properties")
        if not isinstance(props, dict) or not props:
            return f"{path} must declare non-empty properties"
        for key, sub_schema in props.items():
            err = _validate_strict_schema_node(sub_schema, path=f"{path}.properties.{key}")
            if err is not None:
                return err
    elif schema.get("type") == "array":
        items = schema.get("items")
        if isinstance(items, dict):
            return _validate_strict_schema_node(items, path=f"{path}.items")
    return None


def _validate_request_response_format(
    json_body: dict[str, Any] | None,
    *,
    require_strict_json_schema: bool,
) -> str | None:
    if not isinstance(json_body, dict):
        return "Request body must be a JSON object"
    resp_fmt = json_body.get("response_format")
    if resp_fmt is None:
        if require_strict_json_schema:
            return "Missing response_format for strict json_schema mode"
        return None
    if not isinstance(resp_fmt, dict):
        return "response_format must be a JSON object"
    fmt_type = resp_fmt.get("type")
    if fmt_type != "json_schema":
        if require_strict_json_schema:
            return f"Expected response_format.type='json_schema', got {fmt_type!r}"
        return None

    spec = resp_fmt.get("json_schema")
    if not isinstance(spec, dict):
        return "response_format.json_schema must be an object"
    name = spec.get("name")
    if not isinstance(name, str) or not name.strip():
        return "response_format.json_schema.name must be a non-empty string"
    if spec.get("strict") is not True:
        return "response_format.json_schema.strict must be true"
    return _validate_strict_schema_node(spec.get("schema"))


def _build_deterministic_casting_dict(
    npc_facts: dict[str, Any],
    *,
    confidence: float = 0.84,
) -> dict[str, Any]:
    scoped = scope_npc_facts(npc_facts)
    name = str(scoped.get("name", "")).lower()
    subname = str(scoped.get("subname", "")).lower()
    race = str(scoped.get("race", "")).lower()
    sex = str(scoped.get("sex", "")).lower()
    rank = str(scoped.get("rank", "")).lower()
    combined = f"{name} {subname} {rank}"

    if any(k in combined for k in ("elder", "archivist", "sage", "ancient")):
        age_band = "elderly"
    elif any(k in combined for k in ("apprentice", "scout", "initiate")):
        age_band = "young"
    else:
        age_band = "adult"

    if sex == "female":
        pitch = "high" if age_band == "young" else "mid"
    elif any(k in race for k in ("orc", "dwarf", "tauren", "troll")):
        pitch = "low"
    elif any(k in combined for k in ("marshal", "commander", "captain", "smith", "quartermaster")):
        pitch = "low"
    else:
        pitch = "mid"

    if any(k in combined for k in ("smith", "iron", "marshal", "commander", "guard")):
        texture = "rough"
        role = "military_commander"
    elif any(k in combined for k in ("apothecary", "alchemist", "shadow", "ash")):
        texture = "breathy"
        role = "apothecary"
    elif any(k in combined for k in ("archivist", "mage", "scholar", "priest")):
        texture = "resonant"
        role = "scholar"
    else:
        texture = "smooth"
        role = "townsfolk"

    if "dwarf" in race:
        accent_family = "fantasy_highland"
    elif "elf" in race:
        accent_family = "fantasy_arcane"
    elif "orc" in race:
        accent_family = "fantasy_martial"
    else:
        accent_family = "fantasy_common"

    pace = "measured" if role in ("military_commander", "scholar") else "steady"
    energy = "restrained" if role in ("scholar", "apothecary") else "firm"

    allowed_evidence = (
        "name",
        "subname",
        "race",
        "sex",
        "faction",
        "rank",
        "zones",
        "quest_topics",
    )
    evidence_keys = [f"npc.{k}" for k in sorted(scoped.keys()) if k in allowed_evidence]
    if not evidence_keys:
        evidence_keys = ["npc.name"]

    return {
        "age_band": age_band,
        "pitch": pitch,
        "texture": texture,
        "pace": pace,
        "energy": energy,
        "accent_family": accent_family,
        "role": role,
        "confidence": confidence,
        "evidence": evidence_keys,
    }


def _build_deterministic_revision_dict(
    *,
    source_text: str,
    deterministic_text: str,
    context_facts: dict[str, Any],
    confidence: float = 0.86,
) -> dict[str, Any]:
    scoped = scope_revision_context(context_facts)
    spoken = " ".join(deterministic_text.split())
    changes: list[dict[str, str]] = []
    if spoken != deterministic_text:
        changes.append(
            {
                "before": deterministic_text,
                "after": spoken,
                "reason": "normalize_whitespace",
            }
        )

    lowered = spoken.lower()
    labels: list[str] = []
    if "!" in spoken or any(
        w in lowered for w in ("hurry", "quickly", "alert", "attack", "danger")
    ):
        labels.append("urgent")
    elif any(w in lowered for w in ("mourn", "fallen", "grief", "lost")):
        labels.append("sad")
    elif any(w in lowered for w in ("secret", "shadow", "whisper", "arcane")):
        labels.append("mysterious")
    else:
        labels.append("neutral")

    evidence = ["deterministic_text"]
    if scoped.get("content_type"):
        evidence.append(f"context.content_type:{scoped['content_type']}")
    if scoped.get("npc_name"):
        evidence.append("context.npc_name")

    return {
        "spoken_text": spoken or source_text.strip(),
        "delivery_labels": labels,
        "changes": changes,
        "confidence": confidence,
        "evidence": evidence,
    }


class MockTextProvider:
    """In-process deterministic TextProvider for unit and pipeline testing."""

    def __init__(
        self,
        *,
        provider_id: str = "mock-text-local",
        model_id: str = "mock-qwen3.8-27b",
        mode: str = "valid",
    ) -> None:
        if mode not in VALID_MOCK_TEXT_MODES:
            raise ValueError(f"Unsupported mock text mode: {mode!r}")
        self._provider_id = provider_id
        self._model_id = model_id
        self._mode = mode

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def set_mode(self, mode: str) -> None:
        if mode not in VALID_MOCK_TEXT_MODES:
            raise ValueError(f"Unsupported mock text mode: {mode!r}")
        self._mode = mode

    def probe(self) -> bool:
        return self._mode in {"valid", "low_confidence"}

    def infer_casting_brief(self, npc_facts: dict[str, Any]) -> CastingBrief:
        confidence = 0.52 if self._mode == "low_confidence" else 0.84
        payload = _build_deterministic_casting_dict(npc_facts, confidence=confidence)
        if self._mode == "missing_evidence":
            payload.pop("evidence", None)
        elif self._mode == "forbidden_fields":
            payload["race"] = "tampered_factual_race"
        elif self._mode == "malformed_json":
            payload = {"not_a_brief": "prose"}
        return validate_casting_brief_payload(payload)

    def propose_speech_revision(
        self,
        *,
        source_text: str,
        deterministic_text: str,
        context_facts: dict[str, Any],
    ) -> SpeechRevisionProposal:
        confidence = 0.48 if self._mode == "low_confidence" else 0.86
        payload = _build_deterministic_revision_dict(
            source_text=source_text,
            deterministic_text=deterministic_text,
            context_facts=context_facts,
            confidence=confidence,
        )
        if self._mode == "missing_evidence":
            payload.pop("evidence", None)
        elif self._mode == "forbidden_fields":
            payload["source_text"] = "mutated_immutable_source"
        elif self._mode == "malformed_json":
            payload = {"raw": "not valid schema"}
        return validate_speech_revision_payload(payload, model_id=self._model_id)


@dataclass(frozen=True, slots=True)
class RecordedHTTPRequest:
    """Captured HTTP request recorded by LoopbackMockLLMServer."""

    method: str
    path: str
    headers: dict[str, str]
    raw_body: str
    json_body: dict[str, Any] | None
    attempt_index: int


class LoopbackMockLLMServer:
    """Ephemeral OpenAI-compatible HTTP test server bound strictly to 127.0.0.1:0."""

    def __init__(
        self,
        *,
        mode: str = "valid",
        model_id: str = "mock-qwen3.8-27b",
        fail_503_count: int = 2,
        timeout_delay_s: float = 1.5,
        expected_project: str | None = None,
        require_strict_json_schema: bool = False,
        echo_request_id: bool = True,
    ) -> None:
        if mode not in VALID_MOCK_TEXT_MODES:
            raise ValueError(f"Unsupported server mode: {mode!r}")
        self._mode = mode
        self._model_id = model_id
        self._fail_remaining = max(0, int(fail_503_count))
        self._timeout_delay_s = float(timeout_delay_s)
        self._expected_project = expected_project
        self._require_strict_json_schema = bool(require_strict_json_schema)
        self._echo_request_id = bool(echo_request_id)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._recorded: list[RecordedHTTPRequest] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return "127.0.0.1"

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("LoopbackMockLLMServer has not been started")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def recorded_requests(self) -> list[RecordedHTTPRequest]:
        with self._lock:
            return list(self._recorded)

    def clear_recorded_requests(self) -> None:
        with self._lock:
            self._recorded.clear()

    def set_mode(
        self,
        mode: str,
        *,
        fail_503_count: int = 2,
        timeout_delay_s: float | None = None,
        expected_project: str | None = None,
        require_strict_json_schema: bool | None = None,
        echo_request_id: bool | None = None,
    ) -> None:
        if mode not in VALID_MOCK_TEXT_MODES:
            raise ValueError(f"Unsupported server mode: {mode!r}")
        with self._lock:
            self._mode = mode
            self._fail_remaining = max(0, int(fail_503_count))
            if timeout_delay_s is not None:
                self._timeout_delay_s = float(timeout_delay_s)
            if expected_project is not None:
                self._expected_project = expected_project
            if require_strict_json_schema is not None:
                self._require_strict_json_schema = bool(require_strict_json_schema)
            if echo_request_id is not None:
                self._echo_request_id = bool(echo_request_id)

    def _build_response_for_request(
        self,
        json_body: dict[str, Any] | None,
        headers: dict[str, str],
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        with self._lock:
            mode = self._mode
            delay_s = self._timeout_delay_s
            expected_project = self._expected_project
            require_strict_schema = self._require_strict_json_schema
            echo_request_id = self._echo_request_id
            fail_retry = False
            if mode in {"http_503_then_ok", "busy_then_ok"} and self._fail_remaining > 0:
                self._fail_remaining -= 1
                fail_retry = True

        extra_headers: dict[str, str] = {}
        req_id = headers.get("x-request-id")
        if mode == "mismatched_request_id":
            extra_headers["X-Request-ID"] = "mismatched-request-id-0000"
        elif echo_request_id and req_id:
            extra_headers["X-Request-ID"] = req_id

        if expected_project is not None:
            got_project = headers.get("x-project")
            if got_project != expected_project:
                return (
                    403,
                    {
                        "error": {
                            "code": "invalid_project",
                            "message": (
                                f"Expected X-Project={expected_project!r}, got {got_project!r}"
                            ),
                        }
                    },
                    extra_headers,
                )

        if mode == "redirect":
            redirect_headers = dict(extra_headers)
            redirect_headers["Location"] = "https://example.invalid/v1/chat/completions"
            return 302, {"error": {"code": "redirect", "message": "Moved"}}, redirect_headers

        if fail_retry and mode == "http_503_then_ok":
            return (
                503,
                {
                    "error": {
                        "code": "model_unavailable",
                        "message": "Temporary model server overload",
                    }
                },
                extra_headers,
            )
        if fail_retry and mode == "busy_then_ok":
            return (
                429,
                {"error": {"code": "busy", "message": "Server temporarily busy"}},
                extra_headers,
            )

        if mode == "unsupported_schema":
            return (
                422,
                {
                    "error": {
                        "code": "unsupported_schema",
                        "message": "Requested JSON schema grammar is not supported",
                    }
                },
                extra_headers,
            )
        if mode == "context_length_exceeded":
            return (
                413,
                {
                    "error": {
                        "code": "context_length_exceeded",
                        "message": "Prompt plus output reserve exceeds server context window",
                    }
                },
                extra_headers,
            )
        if mode == "busy":
            return (
                429,
                {"error": {"code": "busy", "message": "Local inference queue is full"}},
                extra_headers,
            )
        if mode == "model_unavailable":
            return (
                503,
                {"error": {"code": "model_unavailable", "message": "Local model is not loaded"}},
                extra_headers,
            )
        if mode == "gateway_timeout":
            return (
                504,
                {"error": {"code": "timeout", "message": "Upstream local model inference timeout"}},
                extra_headers,
            )

        if mode == "timeout":
            self._stop_event.wait(delay_s)
            if self._stop_event.is_set():
                return (
                    503,
                    {"error": {"code": "model_unavailable", "message": "Server shutting down"}},
                    extra_headers,
                )

        schema_err = _validate_request_response_format(
            json_body,
            require_strict_json_schema=require_strict_schema,
        )
        if schema_err is not None:
            return (
                422,
                {"error": {"code": "unsupported_schema", "message": schema_err}},
                extra_headers,
            )

        user_payload: dict[str, Any] = {}
        if isinstance(json_body, dict):
            messages = json_body.get("messages", [])
            if isinstance(messages, list):
                for msg in reversed(messages):
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        try:
                            parsed = json.loads(str(msg.get("content", "")))
                            if isinstance(parsed, dict):
                                user_payload = parsed
                        except json.JSONDecodeError:
                            pass
                        break

        task = user_payload.get("task", "casting_brief")
        confidence = 0.48 if mode == "low_confidence" else 0.85

        if task == "probe":
            if mode == "probe_false":
                content = json.dumps({"ok": False})
            elif mode == "malformed_json":
                content = "not valid probe json"
            elif mode == "forbidden_fields":
                content = json.dumps({"ok": True, "unexpected": "field"})
            else:
                content = json.dumps({"ok": True})
        else:
            if task == "speech_revision":
                obj = _build_deterministic_revision_dict(
                    source_text=str(user_payload.get("source_text", "")),
                    deterministic_text=str(user_payload.get("deterministic_text", "")),
                    context_facts=dict(user_payload.get("context_facts") or {}),
                    confidence=confidence,
                )
            else:
                obj = _build_deterministic_casting_dict(
                    dict(user_payload.get("npc_facts") or {}),
                    confidence=confidence,
                )

            if mode == "malformed_json":
                content = "Here is a freeform prose description instead of JSON."
            elif mode == "missing_evidence":
                obj.pop("evidence", None)
                content = json.dumps(obj, ensure_ascii=False)
            elif mode == "forbidden_fields":
                if task == "speech_revision":
                    obj["source_text"] = "unauthorized_overwrite"
                else:
                    obj["race"] = "unauthorized_factual_overwrite"
                content = json.dumps(obj, ensure_ascii=False)
            else:
                content = json.dumps(obj, ensure_ascii=False)

        finish_reason = "stop"
        if mode == "finish_reason_length":
            finish_reason = "length"
        elif mode == "finish_reason_content_filter":
            finish_reason = "content_filter"
        elif mode == "finish_reason_tool_calls":
            finish_reason = "tool_calls"

        message_obj: dict[str, Any] = {
            "role": "assistant",
            "content": content,
        }
        if mode == "refusal":
            message_obj["refusal"] = "Model refused the request."
        elif mode == "finish_reason_tool_calls":
            message_obj["tool_calls"] = [
                {
                    "id": "call_mock_1",
                    "type": "function",
                    "function": {"name": "noop", "arguments": "{}"},
                }
            ]

        response_body: dict[str, Any] = {
            "id": "chatcmpl-mock-001",
            "object": "chat.completion",
            "model": self._model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message_obj,
                    "finish_reason": finish_reason,
                }
            ],
        }
        if mode == "oversized_response":
            response_body["padding"] = "x" * (3 * 1024 * 1024)

        return 200, response_body, extra_headers

    def start(self) -> LoopbackMockLLMServer:
        if self._httpd is not None:
            return self
        self._stop_event.clear()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Silence default stderr access logs during test runs
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_bytes = self.rfile.read(length) if length > 0 else b""
                raw_text = raw_bytes.decode("utf-8", errors="replace")
                parsed_body: dict[str, Any] | None = None
                try:
                    loaded = json.loads(raw_text) if raw_text else None
                    if isinstance(loaded, dict):
                        parsed_body = loaded
                except json.JSONDecodeError:
                    parsed_body = None

                lower_headers = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    attempt_index = len(parent._recorded) + 1
                    parent._recorded.append(
                        RecordedHTTPRequest(
                            method="POST",
                            path=self.path,
                            headers=lower_headers,
                            raw_body=raw_text,
                            json_body=parsed_body,
                            attempt_index=attempt_index,
                        )
                    )

                if self.path != "/v1/chat/completions":
                    error_payload = {"error": {"message": f"Unknown path {self.path}"}}
                    payload = json.dumps(error_payload).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                status, resp_obj, extra_headers = parent._build_response_for_request(
                    parsed_body, lower_headers
                )
                payload = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    for hdr_name, hdr_val in extra_headers.items():
                        self.send_header(hdr_name, hdr_val)
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        # Strictly bind to loopback 127.0.0.1:0 (never 0.0.0.0)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        httpd.daemon_threads = True
        self._httpd = httpd
        self._thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="loopback-mock-llm",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self) -> LoopbackMockLLMServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()
