"""Resolve a voice's delivery settings consistently in local and portable jobs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from wow_voice_remaker.domain import DeliveryPlan

# Shared by the lease, worker preflight and batch selection queries. The
# voice (vp) and text revision (ur) uniquely select a named anchor if present.
SELECTED_ANCHOR_JOIN = """
    LEFT JOIN voice_delivery_anchor va
      ON va.voice_profile_id = vp.id
     AND va.delivery_label = lower(trim(coalesce(json_extract(
             CASE WHEN json_valid(ur.delivery_plan_json) THEN ur.delivery_plan_json END,
             '$.style'
         ), 'neutral')))
"""


def anchored_delivery(plan: DeliveryPlan, anchor: Mapping[str, Any]) -> DeliveryPlan:
    """Apply anchor defaults while preserving explicit per-line changes."""
    if not anchor:
        return plan
    defaults = DeliveryPlan()
    style = str(anchor.get("style") or plan.style).strip() or plan.style
    pace = float(anchor.get("pace", plan.pace)) if plan.pace == defaults.pace else plan.pace
    energy = (
        float(anchor.get("energy", plan.energy)) if plan.energy == defaults.energy else plan.energy
    )
    instruction = " ".join(
        text
        for text in (str(anchor.get("instruction", "")).strip(), plan.instruction.strip())
        if text
    )
    tags = tuple(dict.fromkeys((*anchor.get("tags", ()), *plan.tags)))
    return DeliveryPlan(style=style, pace=pace, energy=energy, instruction=instruction, tags=tags)
