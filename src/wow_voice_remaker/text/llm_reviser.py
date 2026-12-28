"""Optional structured LLM speech-revision and NPC casting-brief orchestrator."""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.dialect import added_dialect
from wow_voice_remaker.domain import (
    ApprovalStatus,
    CastingBrief,
    DeliveryPlan,
    DynamicVarPolicy,
    InsufficientVramError,
    ProviderError,
    TextSchemaValidationError,
    canonical_json,
    sha256_text,
    utc_now_iso,
)
from wow_voice_remaker.providers.contracts import SpeechRevisionProposal, TextProvider
from wow_voice_remaker.providers.text_openai import (
    ALLOWED_NPC_FACT_KEYS,
    ALLOWED_REVISION_CONTEXT_KEYS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    ContextBudgetExceededError,
    scope_npc_facts,
    scope_revision_context,
    validate_casting_brief_payload,
    validate_speech_revision_payload,
)
from wow_voice_remaker.text.normalizer import (
    NormalizationResult,
    TextNormalizer,
)
from wow_voice_remaker.text.pronunciation import PronunciationDictionary
from wow_voice_remaker.text.wow_tokens import unresolved_spoken_fields


@dataclass(frozen=True, slots=True)
class LLMRevisionOutcome:
    """Result of running optional LLM speech revision after deterministic normalization."""

    revision_id: str
    utterance_id: str
    revision_number: int
    spoken_text: str
    spoken_text_sha256: str
    approval_status: str
    used_llm: bool
    fallback_used: bool
    fallback_reason: str | None
    llm_model_id: str | None
    confidence: float | None
    evidence: tuple[str, ...]
    deterministic_result: NormalizationResult
    proposal: SpeechRevisionProposal | None
    created_at: str
    fallback_error_code: str | None = None


@dataclass(frozen=True, slots=True)
class CastingBriefOutcome:
    """Result of inferring and persisting an NPC's casting brief into `inferred_brief_json`."""

    npc_id: str
    brief: CastingBrief
    needs_review: bool
    provider_id: str
    model_id: str
    inferred_at: str


def _parse_json_or_none(raw: Any) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _validate_proposal(proposal: Any) -> SpeechRevisionProposal:
    if not isinstance(proposal, SpeechRevisionProposal):
        raise TextSchemaValidationError("Expected a SpeechRevisionProposal")
    if not isinstance(proposal.model_id, str) or not proposal.model_id.strip():
        raise TextSchemaValidationError("Speech revision model_id must be a non-empty string")
    for value in (proposal.delivery_labels, proposal.changes, proposal.evidence):
        if not isinstance(value, (list, tuple)):
            raise TextSchemaValidationError("Expected lists for labels, changes and evidence")
    return validate_speech_revision_payload(
        {
            "spoken_text": proposal.spoken_text,
            "delivery_labels": list(proposal.delivery_labels),
            "changes": list(proposal.changes),
            "confidence": proposal.confidence,
            "evidence": list(proposal.evidence),
        },
        model_id=proposal.model_id.strip(),
    )


def _validate_casting_brief(brief: Any) -> CastingBrief:
    if not isinstance(brief, CastingBrief) or not isinstance(brief.evidence, (list, tuple)):
        raise TextSchemaValidationError("Expected a CastingBrief with a list of evidence")
    return validate_casting_brief_payload(brief.to_dict())


class LLMReviser:
    """Optional structured LLM revision & casting-brief orchestrator.

    Rules enforced:
    - Deterministic 6-stage normalization always runs first.
    - Text preparation is 100% decoupled from `voice_profile` and audio synthesis.
    - Only strictly scoped factual fields are sent to the TextProvider.
    - Low-confidence proposals (`confidence < confidence_threshold`) are always gated to
      `approval_status = "needs_review"`, and proposals are never auto-approved.
    - `utterance.source_text` and factual `npc` columns are never mutated.
    - Provider/schema/context-budget/VRAM errors can gracefully fall back to deterministic
      revisions so pack creation never depends on an LLM.
    """

    def __init__(
        self,
        db: ProjectDatabase,
        text_provider: TextProvider | None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        *,
        policy: DynamicVarPolicy = DynamicVarPolicy.STRICT_NEUTRAL,
        normalizer: TextNormalizer | None = None,
        max_chunk_chars: int = 280,
        speech_context: Callable[[str], Mapping[str, str]] | None = None,
    ) -> None:
        if isinstance(confidence_threshold, bool) or not isinstance(
            confidence_threshold, int | float
        ):
            raise ValueError("confidence_threshold must be a number in [0.0, 1.0]")
        threshold = float(confidence_threshold)
        if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError(
                f"confidence_threshold must be within [0.0, 1.0], got {confidence_threshold}"
            )

        self.db = db
        self.text_provider = text_provider
        self.confidence_threshold = threshold
        self.policy = (
            policy if isinstance(policy, DynamicVarPolicy) else DynamicVarPolicy(policy)
        )
        self._explicit_normalizer = normalizer
        self.max_chunk_chars = max_chunk_chars
        # Describes how an NPC speaks. The caller derives it, so text stays free of voices.
        self._speech_context = speech_context

    def probe_provider(self) -> bool:
        """Verify optional TextProvider readiness without touching corpus or voice profiles."""
        if self.text_provider is None:
            return False
        probe_fn = getattr(self.text_provider, "probe", None)
        if callable(probe_fn):
            return bool(probe_fn())
        return True

    @staticmethod
    def _classify_fallback_error_code(exc: Exception) -> str:
        if isinstance(exc, ContextBudgetExceededError):
            return exc.error_code
        if isinstance(exc, InsufficientVramError):
            return exc.code
        if isinstance(exc, TextSchemaValidationError):
            code = getattr(exc, "error_code", None)
            return str(code) if isinstance(code, str) and code else "schema_validation_error"
        code = getattr(exc, "error_code", None)
        return str(code) if isinstance(code, str) and code else "provider_error"

    def _resolve_normalizer(
        self,
        project_id: str,
        locale: str,
        pronunciation_dict: PronunciationDictionary | None,
    ) -> TextNormalizer:
        if pronunciation_dict is None:
            if self._explicit_normalizer is not None:
                pronunciation_dict = self._explicit_normalizer.pronunciation_dict
            else:
                pronunciation_dict = PronunciationDictionary.load_from_db(
                    self.db, project_id, locale=locale
                )
        if self._explicit_normalizer is not None:
            norm = TextNormalizer(
                pronunciation_dict=pronunciation_dict,
                policy=self._explicit_normalizer.policy,
                neutral_substitutions=self._explicit_normalizer.neutral_substitutions,
                max_chunk_chars=self._explicit_normalizer.max_chunk_chars,
                ruleset_version=self._explicit_normalizer.ruleset_version,
            )
        else:
            norm = TextNormalizer(
                pronunciation_dict=pronunciation_dict,
                policy=self.policy,
                max_chunk_chars=self.max_chunk_chars,
            )
        return norm

    def _build_scoped_revision_context(
        self,
        utterance_row: Any,
        npc_row: Any | None,
        normalized: NormalizationResult,
    ) -> dict[str, Any]:
        raw_context: dict[str, Any] = {
            "game_flavor": str(utterance_row["game_flavor"]),
            "locale": str(utterance_row["locale"]),
            "content_type": str(utterance_row["content_type"]),
        }
        if npc_row is not None:
            if npc_row["name"]:
                raw_context["npc_name"] = str(npc_row["name"])
            if npc_row["subname"]:
                raw_context["subname"] = str(npc_row["subname"])
            if npc_row["race"]:
                raw_context["race"] = str(npc_row["race"])
            if npc_row["sex"]:
                raw_context["sex"] = str(npc_row["sex"])
            zones = _parse_json_or_none(npc_row["zones_json"])
            if isinstance(zones, list) and zones and isinstance(zones[0], str):
                raw_context["zone"] = zones[0]
            if self._speech_context is not None:
                raw_context.update(self._speech_context(str(npc_row["id"])))

        # Reuse actual matches so the prompt respects word boundaries and overlaps.
        hints = {
            step["rule_id"].removeprefix("pronunciation:"): step["after"]
            for step in normalized.transformation_log
            if step["stage"] == 4 and step["rule_id"].startswith("pronunciation:")
        }
        if hints:
            raw_context["pronunciation_hints"] = [
                {"term": term, "spoken_form": spoken} for term, spoken in hints.items()
            ]

        return scope_revision_context(raw_context)

    def _build_scoped_npc_facts(self, npc_row: Any) -> dict[str, Any]:
        raw_facts: dict[str, Any] = {
            "entity_type": str(npc_row["entity_type"]),
            "entity_id": int(npc_row["entity_id"]),
            "game_flavor": str(npc_row["game_flavor"]),
            "locale": str(npc_row["locale"]),
            "name": str(npc_row["name"]),
        }
        for col in ("subname", "race", "sex", "faction", "rank"):
            if npc_row[col] is not None and str(npc_row[col]).strip():
                raw_facts[col] = str(npc_row[col]).strip()

        zones = _parse_json_or_none(npc_row["zones_json"])
        if isinstance(zones, list) and zones:
            clean_zones = [str(z).strip() for z in zones if isinstance(z, str) and z.strip()]
            if clean_zones:
                raw_facts["zones"] = clean_zones

        factual_meta = _parse_json_or_none(npc_row["factual_meta_json"])
        if isinstance(factual_meta, dict):
            for extra_key in ("profession", "class", "role_hint", "quest_topics"):
                val = factual_meta.get(extra_key)
                if val is not None:
                    raw_facts[extra_key] = val

        # Strictly enforce factual-only allow-list (never includes inferred_brief_json)
        return scope_npc_facts(raw_facts)

    def _insert_revision(
        self,
        *,
        utterance_id: str,
        selected_conflict_id: str | None,
        spoken_text: str,
        ruleset_version: str,
        llm_model_id: str | None,
        delivery_plan: DeliveryPlan,
        transformation_log: list[dict[str, Any]],
        dynamic_var_status: str,
        confidence: float | None,
        evidence_payload: dict[str, Any] | None,
        approval_status: str,
    ) -> tuple[str, int, str, str]:
        spoken_sha = sha256_text(spoken_text)
        revision_id = f"rev-{uuid.uuid4().hex[:16]}"
        created_at = utc_now_iso()

        with self.db.transaction():
            revision_number = self.db.next_revision_number(
                utterance_id, selected_conflict_id
            )
            self.db.execute(
                """
                INSERT INTO utterance_revision (
                    id, utterance_id, revision_number, spoken_text, spoken_text_sha256,
                    ruleset_version, llm_model_id, delivery_plan_json, transformation_log_json,
                    dynamic_var_status, confidence, evidence_json, approval_status,
                    reviewed_by, reviewed_at, created_at, source_conflict_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    revision_id,
                    utterance_id,
                    revision_number,
                    spoken_text,
                    spoken_sha,
                    ruleset_version,
                    llm_model_id,
                    canonical_json(delivery_plan.to_dict()),
                    canonical_json(transformation_log),
                    dynamic_var_status,
                    confidence,
                    canonical_json(evidence_payload) if evidence_payload is not None else None,
                    approval_status,
                    None,
                    None,
                    created_at,
                    selected_conflict_id,
                ),
            )

        return revision_id, revision_number, spoken_sha, created_at

    def propose_revision(
        self,
        utterance_id: str,
        *,
        policy: DynamicVarPolicy | None = None,
        pronunciation_dict: PronunciationDictionary | None = None,
        fallback_to_deterministic: bool = True,
        unavailable_code: str | None = None,
        max_chunk_chars: int | None = None,
    ) -> LLMRevisionOutcome:
        """Run deterministic normalization first, then request a structured LLM speech revision."""
        utt_row = self.db.fetchone(
            """
            SELECT id, project_id, game_flavor, locale, content_type, npc_id,
                   effective_source_text, selected_conflict_id
            FROM effective_utterance
            WHERE id = ?
            """,
            (utterance_id,),
        )
        if utt_row is None:
            raise LookupError(f"Utterance not found: {utterance_id!r}")

        npc_row = None
        if utt_row["npc_id"] is not None:
            npc_row = self.db.fetchone(
                """
                SELECT id, entity_type, entity_id, game_flavor, locale, name, subname,
                       race, sex, faction, rank, zones_json, factual_meta_json
                FROM npc
                WHERE id = ? AND project_id = ?
                """,
                (str(utt_row["npc_id"]), utt_row["project_id"]),
            )

        project_id = str(utt_row["project_id"])
        locale = str(utt_row["locale"])
        source_text = str(utt_row["effective_source_text"])

        # Step 1: Deterministic 6-stage normalization ALWAYS runs first
        normalizer = self._resolve_normalizer(project_id, locale, pronunciation_dict)
        det_result = normalizer.normalize(
            source_text,
            locale=locale,
            policy=policy,
            max_chunk_chars=max_chunk_chars,
        )

        # A texture or line break alone provides no dialogue for a model to revise.
        empty = not det_result.spoken_text.strip()
        if det_result.dynamic_var_status == "excluded_dynamic" or empty:
            status = ApprovalStatus.NEEDS_REVIEW.value if empty else ApprovalStatus.DRAFT.value
            rev_id, rev_num, spoken_sha, created_at = self._insert_revision(
                utterance_id=utterance_id,
                selected_conflict_id=utt_row["selected_conflict_id"],
                spoken_text=det_result.spoken_text,
                ruleset_version=det_result.ruleset_version,
                llm_model_id=None,
                delivery_plan=DeliveryPlan(),
                transformation_log=list(det_result.transformation_log),
                dynamic_var_status=det_result.dynamic_var_status,
                confidence=None,
                evidence_payload=None,
                approval_status=status,
            )
            return LLMRevisionOutcome(
                revision_id=rev_id,
                utterance_id=utterance_id,
                revision_number=rev_num,
                spoken_text=det_result.spoken_text,
                spoken_text_sha256=spoken_sha,
                approval_status=status,
                used_llm=False,
                fallback_used=False,
                fallback_reason="empty_spoken_text" if empty else "excluded_dynamic",
                llm_model_id=None,
                confidence=None,
                evidence=(),
                deterministic_result=det_result,
                proposal=None,
                created_at=created_at,
            )

        # Step 2: Optional LLM call with strictly scoped factual context
        context_facts = self._build_scoped_revision_context(
            utt_row, npc_row, det_result
        )

        proposal: SpeechRevisionProposal | None = None
        fallback_reason: str | None = None
        fallback_error_code: str | None = None

        if self.text_provider is None or unavailable_code:
            if not fallback_to_deterministic:
                raise ProviderError("Text provider unavailable for speech revision")
            fallback_reason = (
                "Text provider unavailable for this batch" if unavailable_code
                else "No TextProvider configured"
            )
            fallback_error_code = unavailable_code or "no_provider"
        else:
            try:
                raw_proposal = self.text_provider.propose_speech_revision(
                    source_text=source_text,
                    deterministic_text=det_result.spoken_text,
                    context_facts=context_facts,
                )
                proposal = _validate_proposal(raw_proposal)
            except (
                ContextBudgetExceededError,
                InsufficientVramError,
                ProviderError,
                RuntimeError,
                OSError,
                ValueError,
            ) as exc:
                if not fallback_to_deterministic:
                    raise
                fallback_reason = str(exc)
                fallback_error_code = self._classify_fallback_error_code(exc)

        # Step 3a: Graceful fallback to deterministic revision on provider failure
        if proposal is None:
            fallback_log = list(det_result.transformation_log)
            fallback_log.append(
                {
                    "stage": "llm",
                    "rule_id": "llm_fallback_deterministic",
                    "before": det_result.spoken_text,
                    "after": det_result.spoken_text,
                    "error_code": fallback_error_code or "provider_unavailable",
                    "reason": fallback_reason or "provider_unavailable",
                }
            )
            approval_status = (
                ApprovalStatus.NEEDS_REVIEW.value
                if det_result.unsupported_tokens
                else ApprovalStatus.DRAFT.value
            )
            rev_id, rev_num, spoken_sha, created_at = self._insert_revision(
                utterance_id=utterance_id,
                selected_conflict_id=utt_row["selected_conflict_id"],
                spoken_text=det_result.spoken_text,
                ruleset_version=det_result.ruleset_version,
                llm_model_id=None,
                delivery_plan=DeliveryPlan(),
                transformation_log=fallback_log,
                dynamic_var_status=det_result.dynamic_var_status,
                confidence=None,
                evidence_payload={
                    "fallback_to_deterministic": True,
                    "fallback_reason": fallback_reason,
                    "fallback_error_code": fallback_error_code,
                },
                approval_status=approval_status,
            )
            return LLMRevisionOutcome(
                revision_id=rev_id,
                utterance_id=utterance_id,
                revision_number=rev_num,
                spoken_text=det_result.spoken_text,
                spoken_text_sha256=spoken_sha,
                approval_status=approval_status,
                used_llm=False,
                fallback_used=True,
                fallback_reason=fallback_reason,
                fallback_error_code=fallback_error_code,
                llm_model_id=None,
                confidence=None,
                evidence=(),
                deterministic_result=det_result,
                proposal=None,
                created_at=created_at,
            )

        # Step 3b: Persist validated LLM revision with strict confidence gating
        remaining = unresolved_spoken_fields(proposal.spoken_text)
        # Changed wording no longer matches the text on screen, so a person has to agree.
        dialect = added_dialect(det_result.spoken_text, proposal.spoken_text)
        reworded = (
            "dialect_wording" in context_facts and proposal.spoken_text != det_result.spoken_text
        )
        needs_review = (
            proposal.confidence < self.confidence_threshold
            or bool(det_result.unsupported_tokens)
            or bool(remaining)
            or bool(dialect)
            or reworded
        )
        approval_status = (
            ApprovalStatus.NEEDS_REVIEW.value if needs_review else ApprovalStatus.DRAFT.value
        )

        primary_style = proposal.delivery_labels[0] if proposal.delivery_labels else "neutral"
        delivery_plan = DeliveryPlan(
            style=primary_style,
            tags=proposal.delivery_labels,
        )

        combined_log = list(det_result.transformation_log)
        for field_name in remaining:
            combined_log.append({
                "stage": "llm", "rule_id": "unresolved_spoken_field",
                "unsupported_token": field_name,
            })
        if dialect:
            combined_log.append({
                "stage": "llm", "rule_id": "added_dialect_wording", "words": list(dialect),
            })
        if proposal.changes:
            for change in proposal.changes:
                combined_log.append(
                    {
                        "stage": "llm",
                        "rule_id": "llm_speech_revision",
                        "before": change.get("before", det_result.spoken_text),
                        "after": change.get("after", proposal.spoken_text),
                        "reason": change.get("reason", ""),
                    }
                )
        else:
            combined_log.append(
                {
                    "stage": "llm",
                    "rule_id": "llm_speech_revision",
                    "before": det_result.spoken_text,
                    "after": proposal.spoken_text,
                }
            )

        provider_id = (
            self.text_provider.provider_id if self.text_provider is not None else "unknown"
        )
        evidence_payload = {
            "evidence": list(proposal.evidence),
            "changes": list(proposal.changes),
            "provider_id": provider_id,
            "model_id": proposal.model_id,
            "confidence_threshold": self.confidence_threshold,
            "needs_review": needs_review,
        }

        rev_id, rev_num, spoken_sha, created_at = self._insert_revision(
            utterance_id=utterance_id,
            selected_conflict_id=utt_row["selected_conflict_id"],
            spoken_text=proposal.spoken_text,
            ruleset_version=det_result.ruleset_version,
            llm_model_id=proposal.model_id,
            delivery_plan=delivery_plan,
            transformation_log=combined_log,
            dynamic_var_status=(
                "unsupported_dynamic" if remaining else det_result.dynamic_var_status
            ),
            confidence=proposal.confidence,
            evidence_payload=evidence_payload,
            approval_status=approval_status,
        )

        return LLMRevisionOutcome(
            revision_id=rev_id,
            utterance_id=utterance_id,
            revision_number=rev_num,
            spoken_text=proposal.spoken_text,
            spoken_text_sha256=spoken_sha,
            approval_status=approval_status,
            used_llm=True,
            fallback_used=False,
            fallback_reason=None,
            llm_model_id=proposal.model_id,
            confidence=proposal.confidence,
            evidence=proposal.evidence,
            deterministic_result=det_result,
            proposal=proposal,
            created_at=created_at,
        )

    def infer_npc_casting_brief(self, npc_id: str) -> CastingBriefOutcome:
        """Infer a casting brief from factual NPC fields and write ONLY `inferred_brief_json`."""
        if self.text_provider is None:
            raise ProviderError("No TextProvider configured for NPC casting-brief inference")

        npc_row = self.db.fetchone(
            """
            SELECT id, entity_type, entity_id, game_flavor, locale, name, subname,
                   race, sex, faction, rank, zones_json, factual_meta_json
            FROM npc
            WHERE id = ?
            """,
            (npc_id,),
        )
        if npc_row is None:
            raise LookupError(f"NPC not found: {npc_id!r}")

        scoped_facts = self._build_scoped_npc_facts(npc_row)
        raw_brief = self.text_provider.infer_casting_brief(scoped_facts)
        brief = _validate_casting_brief(raw_brief)

        needs_review = brief.confidence < self.confidence_threshold
        inferred_at = utc_now_iso()
        stored_payload: dict[str, Any] = {
            **brief.to_dict(),
            "provider_id": self.text_provider.provider_id,
            "model_id": self.text_provider.model_id,
            "confidence_threshold": self.confidence_threshold,
            "needs_review": needs_review,
            "inferred_at": inferred_at,
        }

        # Strictly update ONLY `inferred_brief_json`; factual columns are never modified.
        with self.db.transaction():
            self.db.execute(
                "UPDATE npc SET inferred_brief_json = ? WHERE id = ?",
                (canonical_json(stored_payload), npc_id),
            )

        return CastingBriefOutcome(
            npc_id=npc_id,
            brief=brief,
            needs_review=needs_review,
            provider_id=self.text_provider.provider_id,
            model_id=self.text_provider.model_id,
            inferred_at=inferred_at,
        )


__all__ = [
    "ALLOWED_NPC_FACT_KEYS",
    "ALLOWED_REVISION_CONTEXT_KEYS",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "CastingBriefOutcome",
    "LLMReviser",
    "LLMRevisionOutcome",
]
