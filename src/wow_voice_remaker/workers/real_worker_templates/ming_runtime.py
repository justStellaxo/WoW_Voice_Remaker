"""Small adapter shared with the single-file runner for the two upstream Ming APIs."""

from __future__ import annotations

from typing import Any


class MingRuntime:
    """Load one reference implementation. The two variants use separate environments."""

    _languages = {
        "en": "English",
        "zh": "Chinese",
        "de": "German",
        "es": "Spanish",
        "fr": "French",
        "ko": "Korean",
        "ja": "Japanese",
    }

    def __init__(self, checkpoint: str, *, device: str, tiny: bool) -> None:
        self.tiny = tiny
        if tiny:
            from ming_tiny import MingTinyTTS

            self.model = MingTinyTTS.from_pretrained(
                checkpoint,
                device=device,
                dtype="bf16",
                text_normalization=False,
            )
        else:
            from ming_tts import MingTTS

            self.model = MingTTS(checkpoint, device=device, text_normalization=False)

    @classmethod
    def language(cls, locale: str) -> str:
        key = locale.strip().lower()[:2]
        if key not in cls._languages:
            raise ValueError(f"Unsupported Ming locale {locale!r}")
        return cls._languages[key]

    def _render(self, **args: Any) -> tuple[Any, int]:
        if self.tiny:
            wav = self.model.generate(**args).waveform
        else:
            wav = self.model.synthesize(**args)
        return wav, int(self.model.sample_rate)

    def design(self, text: str, description: str) -> tuple[Any, int]:
        if self.tiny:
            return self._render(task="voice_design", text=text, style=description)
        return self._render(
            task="VOICE_DESIGN",
            text=text,
            controls={"style": description},
            use_zero_spk_emb=True,
        )

    def speak(
        self,
        text: str,
        locale: str,
        *,
        reference: str | None = None,
        transcript: str | None = None,
        delivery: dict[str, Any] | None = None,
    ) -> tuple[Any, int]:
        language = self.language(locale)
        transcript = (transcript or "").strip()
        if reference and transcript:
            multi = language not in {"English", "Chinese"}
            if self.tiny:
                return self._render(
                    task="multilingual" if multi else "seed",
                    text=text,
                    prompt_wav=reference,
                    prompt_text=transcript,
                    target_language=language,
                )
            return self._render(
                task="MULTILINGUAL" if multi else "TTS",
                text=text,
                prompt_wav_path=reference,
                prompt_text=transcript,
                language_id=language,
                use_spk_emb=True,
            )

        plan = delivery or {}
        style = str(plan.get("style") or "neutral").strip()
        instruction = str(plan.get("instruction") or "").strip()
        if not instruction:
            instruction = f"Read in {language} with a natural {style} delivery."
        if plan.get("pace", 1.0) != 1.0:
            instruction += f" Speaking rate: {float(plan['pace']):g} times normal."
        if plan.get("energy", 0.5) != 0.5:
            instruction += f" Energy: {float(plan['energy']):g} on a scale from 0 to 1."
        if self.tiny:
            return self._render(
                task="freeform",
                text=text,
                instruction=instruction,
                prompt_wav=reference,
            )
        return self._render(
            task="FREEFORM",
            text=text,
            instruction=instruction,
            prompt_wav_path=reference,
            use_spk_emb=bool(reference),
            use_zero_spk_emb=not reference,
        )
