"""Give a voice a recording that clone engines copy, together with where it came from."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any

from wow_voice_remaker.audio.mastering import FFmpegTools, decode_to_wav, probe_audio
from wow_voice_remaker.database import ProjectDatabase
from wow_voice_remaker.domain import (
    ApprovalStatus,
    CreationMethod,
    ProfileStatus,
    ProvenanceError,
    QCStatus,
    utc_now_iso,
)
from wow_voice_remaker.storage.artifact_store import ArtifactStore
from wow_voice_remaker.voices.registry import VoiceRegistry

MIN_SECONDS, MAX_SECONDS = 3, 30


def attach_recording(
    db: ProjectDatabase,
    store: ArtifactStore,
    project_id: str,
    slug: str,
    audio_path: Path | str,
    transcript: str,
    *,
    generated_with: str = "",
    consent: str = "",
    tools: FFmpegTools | None = None,
) -> dict[str, Any]:
    """Create a new draft version of a voice that speaks like the recording.

    Name either the models that generated the recording, or the consent of the person in it.
    Only generated recordings may later leave this computer in a remote batch.
    """
    transcript, generated_with, consent = (
        value.strip() for value in (transcript, generated_with, consent)
    )
    if not transcript:
        raise ValueError("Give the exact words of the recording")
    if bool(generated_with) == bool(consent):
        raise ProvenanceError(
            "Say either which models generated the recording or how its speaker agreed"
        )
    registry = VoiceRegistry(db)
    current = registry.get_profile_by_slug(project_id, slug)
    if current is None or current["status"] == ProfileStatus.RETIRED:
        raise KeyError(f"No active voice named {slug!r}")

    with tempfile.TemporaryDirectory(prefix="wvr-voice-") as tmp:
        wav = decode_to_wav(audio_path, Path(tmp) / "voice.wav", channels=1, tools=tools)
        info = probe_audio(wav, tools=tools)
        if not MIN_SECONDS * 1000 <= info.duration_ms <= MAX_SECONDS * 1000:
            raise ValueError(
                f"The recording must last {MIN_SECONDS} to {MAX_SECONDS} seconds, "
                f"not {info.duration_ms / 1000:.1f}"
            )
        stored = store.store_file("references", wav, ext="wav")

    if generated_with:
        origin = {
            "creation_method": CreationMethod.VOICE_DESIGN,
            "rights_status": "original_design",
            "consent_notes":
                f"Generated voice, not a recording of a person. Made with {generated_with}.",
        }
    else:
        origin = {
            "creation_method": CreationMethod.CONTRIBUTOR_SELF,
            "rights_status": "contributor_consented",
            "consent_notes": consent,
        }
    with db.transaction():
        db.execute(
            """
            INSERT INTO artifact (
                id, project_id, kind, rel_path, sha256, byte_size, format, sample_rate_hz,
                channels, duration_ms, qc_status, qc_summary_json, approval_status, created_at
            ) VALUES (?, ?, 'references', ?, ?, ?, 'wav', ?, ?, ?, ?, NULL, ?, ?)
            """,
            (
                f"art-{uuid.uuid4().hex[:16]}", project_id, stored.rel_path, stored.sha256,
                stored.byte_size, info.sample_rate_hz, info.channels, info.duration_ms,
                QCStatus.PENDING.value, ApprovalStatus.DRAFT.value, utc_now_iso(),
            ),
        )
        return registry.bump_profile(
            current["id"], reference_audio_sha256=stored.sha256, reference_transcript=transcript,
            reusable_prompt_sha256=None, **origin,
        )


__all__ = ["MAX_SECONDS", "MIN_SECONDS", "attach_recording"]
