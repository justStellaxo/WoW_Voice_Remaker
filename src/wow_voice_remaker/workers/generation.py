"""Common synthesis controls for supervised workers and portable batches."""

from __future__ import annotations

import random
import sys
from typing import Any

from wow_voice_remaker.domain import DeliveryPlan, WorkerError, validate_seed
from wow_voice_remaker.workers.protocol import E_INVALID_PARAMS


def request_seed(params: dict[str, Any]) -> int:
    try:
        return validate_seed(params.get("seed", 0))
    except ValueError as exc:
        raise WorkerError(E_INVALID_PARAMS, str(exc)) from exc


def request_delivery(params: dict[str, Any]) -> DeliveryPlan:
    try:
        return DeliveryPlan.from_dict(params.get("delivery", {}))
    except ValueError as exc:
        raise WorkerError(E_INVALID_PARAMS, str(exc)) from exc


def set_seed(seed: int) -> None:
    """Seed each loaded runtime before inference. Also embedded in the portable runner."""
    random.seed(seed)
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        numpy.random.seed(seed % (2**32))
    torch = sys.modules.get("torch")
    if torch is not None:
        # torch.manual_seed sets the generators for all devices.
        torch.manual_seed(seed)
