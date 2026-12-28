"""Multi-take TTS evaluation harness and blind A/B review bundle generator."""

from __future__ import annotations

import html
import json
import math
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from wow_voice_remaker.audio.mastering import AudioMasteringPipeline, FFmpegTools
from wow_voice_remaker.audio.presets import CLASSIC_VOICEOVER_MP3_64K, MasteringPreset
from wow_voice_remaker.audio.worker_wav import verify_synthesis_result
from wow_voice_remaker.config import cpu_worker_count
from wow_voice_remaker.domain import (
    AudioMasteringError,
    DeliveryPlan,
    RemakerError,
    sha256_text,
    utc_now_iso,
    validate_seed,
)
from wow_voice_remaker.providers.contracts import ASRProvider, SynthesisRequest, TTSProvider
from wow_voice_remaker.providers.mock_asr import MockASRProvider
from wow_voice_remaker.providers.synthetic_tts import SyntheticTTSProvider
from wow_voice_remaker.qc.acoustics import AcousticReport, analyze_acoustics
from wow_voice_remaker.qc.consistency import ProfileClip, compare_profile_clips
from wow_voice_remaker.qc.signal_qc import SignalQCAnalyzer
from wow_voice_remaker.qc.text_qc import TextQCAnalyzer, check_entity_watchlist, recognition_mode
from wow_voice_remaker.security.secrets import LogRedactor

DEFAULT_BAKEOFF_SEEDS: tuple[int, ...] = (101, 202, 303)
_SampleTask = tuple[str, str, TTSProvider, dict[str, Any], int]


def load_eval_corpus(path: Path | str) -> dict[str, Any]:
    """Load and validate an evaluation corpus JSON file (e.g. `eval_corpus.json`)."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"Evaluation corpus not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise RemakerError(f"Invalid eval corpus JSON in {file_path}: expected object with 'items'")
    seen: set[str] = set()
    for index, item in enumerate(data["items"]):
        if not isinstance(item, dict):
            raise RemakerError(f"Eval item {index} must be an object")
        for key in ("id", "text"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise RemakerError(f"Eval item {index} requires a non-empty {key}")
        item_id = item["id"].strip()
        if item_id in seen:
            raise RemakerError(f"Duplicate eval item ID {item_id!r}")
        item["id"] = item_id
        seen.add(item_id)
        if not isinstance(item.get("archetype", {}), dict):
            raise RemakerError(f"Eval item {index} requires an archetype object")
        terms = item.get("watchlist_entities", [])
        if not isinstance(terms, list) or not all(isinstance(t, str) and t.strip() for t in terms):
            raise RemakerError(f"Eval item {index} has an invalid watchlist")
    return data


def load_entity_watchlist(path: Path | str) -> tuple[str, ...]:
    """Load fantasy proper-noun watch-list terms from `entity_watchlist.json`."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"Entity watchlist not found: {file_path}")
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        raise RemakerError(
            f"Invalid entity watchlist JSON in {file_path}: expected object with 'entities'"
        )
    terms: list[str] = []
    for entry in data["entities"]:
        term = entry.get("term") if isinstance(entry, dict) else None
        if not isinstance(term, str) or not term.strip():
            raise RemakerError("Watchlist entries must have a non-empty term")
        terms.append(term.strip())
    return tuple(terms)


@dataclass(frozen=True, slots=True)
class BakeoffSampleMetrics:
    """Per-sample automated metrics recorded during a bake-off run."""

    sample_id: str
    engine_id: str
    model_revision: str
    item_id: str
    category: str
    seed: int
    succeeded: bool
    error: str | None
    audio_rel_path: str | None
    duration_ms: int
    rtf: float
    peak_vram_mb: int
    measured_lufs: float | None
    measured_true_peak_dbtp: float | None
    signal_qc_passed: bool
    signal_failed_codes: tuple[str, ...]
    wer: float | None
    cer: float | None
    watchlist_referenced: int
    watchlist_hits: int
    missing_entities: tuple[str, ...]
    acoustics: AcousticReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "engine_id": self.engine_id,
            "model_revision": self.model_revision,
            "item_id": self.item_id,
            "category": self.category,
            "seed": self.seed,
            "succeeded": self.succeeded,
            "error": self.error,
            "audio_rel_path": self.audio_rel_path,
            "duration_ms": self.duration_ms,
            "rtf": self.rtf,
            "peak_vram_mb": self.peak_vram_mb,
            "measured_lufs": self.measured_lufs,
            "measured_true_peak_dbtp": self.measured_true_peak_dbtp,
            "signal_qc_passed": self.signal_qc_passed,
            "signal_failed_codes": list(self.signal_failed_codes),
            "wer": self.wer,
            "cer": self.cer,
            "watchlist_referenced": self.watchlist_referenced,
            "watchlist_hits": self.watchlist_hits,
            "missing_entities": list(self.missing_entities),
            "acoustics": self.acoustics.to_dict() if self.acoustics is not None else None,
        }


@dataclass(frozen=True, slots=True)
class BakeoffEngineSummary:
    """Aggregate evaluation metrics across all corpus items & seeds for one TTS engine."""

    engine_id: str
    model_revision: str
    total_runs: int
    succeeded_runs: int
    failed_runs: int
    failure_rate: float
    signal_qc_pass_rate: float
    mean_rtf: float | None
    max_peak_vram_mb: int
    mean_lufs: float | None
    mean_true_peak_dbtp: float | None
    mean_wer: float | None
    mean_cer: float | None
    watchlist_hit_rate: float | None
    acoustics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "model_revision": self.model_revision,
            "total_runs": self.total_runs,
            "succeeded_runs": self.succeeded_runs,
            "failed_runs": self.failed_runs,
            "failure_rate": self.failure_rate,
            "signal_qc_pass_rate": self.signal_qc_pass_rate,
            "mean_rtf": self.mean_rtf,
            "max_peak_vram_mb": self.max_peak_vram_mb,
            "mean_lufs": self.mean_lufs,
            "mean_true_peak_dbtp": self.mean_true_peak_dbtp,
            "mean_wer": self.mean_wer,
            "mean_cer": self.mean_cer,
            "watchlist_hit_rate": self.watchlist_hit_rate,
            "acoustics": self.acoustics,
        }


@dataclass(frozen=True, slots=True)
class BakeoffReport:
    """Complete output of a multi-engine bake-off run."""

    output_dir: Path
    blind_json_path: Path
    blind_html_path: Path
    unblinding_key_path: Path
    report_json_path: Path
    seeds: tuple[int, ...]
    item_count: int
    engine_summaries: tuple[BakeoffEngineSummary, ...]
    samples: tuple[BakeoffSampleMetrics, ...]
    generated_at: str
    asr_mode: str = "none"
    cpu_workers: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "asr_mode": self.asr_mode,
            "cpu_workers": self.cpu_workers,
            "blind_json_path": str(self.blind_json_path),
            "blind_html_path": str(self.blind_html_path),
            "unblinding_key_path": str(self.unblinding_key_path),
            "report_json_path": str(self.report_json_path),
            "seeds": list(self.seeds),
            "item_count": self.item_count,
            "engine_summaries": [s.to_dict() for s in self.engine_summaries],
            "sample_count": len(self.samples),
            "generated_at": self.generated_at,
        }


def _mean_or_none(values: Sequence[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return None
    return round(sum(finite) / len(finite), 4)


def _analyze_raw_take(path: Path, text: str) -> AcousticReport | None:
    """Advisory estimates must not turn a rendered sample into a failure."""
    try:
        return analyze_acoustics(path, text)
    except AudioMasteringError:
        return None


def _summarize_acoustics(
    samples: Sequence[BakeoffSampleMetrics], texts: Mapping[str, str]
) -> dict[str, Any] | None:
    """Describe noise and decay per engine and compare the takes of each item.

    Every item has its own voice, so different items are never compared.
    """
    takes: dict[str, list[ProfileClip]] = {}
    for sample in samples:
        if sample.acoustics is not None:
            takes.setdefault(sample.item_id, []).append(
                ProfileClip(sample.sample_id, sample.acoustics, texts[sample.item_id])
            )
    if not takes:
        return None
    reports = [clip.report for clips in takes.values() for clip in clips]

    def typical(values: Sequence[float | None]) -> float | None:
        known = [value for value in values if value is not None]
        return round(median(known), 2) if known else None

    ranges = []
    for clips in takes.values():
        pitches = [c.report.pitch_median_hz for c in clips if c.report.pitch_median_hz]
        if len(pitches) > 1:
            ranges.append(12.0 * math.log2(max(pitches) / min(pitches)))
    return {
        "advisory": True,
        "calibrated": False,
        "measured_samples": len(reports),
        "median_snr_estimate_db": typical([r.snr_estimate_db for r in reports]),
        "median_harmonicity_estimate_db": typical([r.harmonicity_estimate_db for r in reports]),
        "median_decay_rt60_estimate_ms": typical([r.decay_rt60_estimate_ms for r in reports]),
        "median_take_pitch_range_semitones": typical(ranges),
        "finding_count": sum(len(r.findings) for r in reports),
        "takes_by_item": {
            item_id: compare_profile_clips(clips).to_dict()
            for item_id, clips in sorted(takes.items())
        },
    }


def _render_blind_html(packet: Mapping[str, Any]) -> str:
    """Render a self-contained blind A/B HTML listening sheet containing ZERO engine names."""
    blocks: list[str] = []
    for trial in packet.get("trials", []):
        item_id = html.escape(str(trial["item_id"]))
        category = html.escape(str(trial["category"]))
        delivery = html.escape(str(trial["delivery"]))
        text = html.escape(str(trial["text"]))

        cand_rows: list[str] = []
        for cand in trial.get("candidates", []):
            sid = html.escape(str(cand["sample_id"]))
            rel = html.escape(str(cand["audio_rel_path"]))
            dur_s = round(int(cand["duration_ms"]) / 1000.0, 2)
            cand_rows.append(
                "      <div class='candidate'>"
                f"<strong>{sid}</strong> ({dur_s:.2f}s) "
                f"<audio controls preload='none' src='{rel}'></audio> "
                f"<label>Score (1-5): <input type='number' min='1' max='5' name='{sid}'></label>"
                "</div>"
            )
        candidates_html = "\n".join(cand_rows) or "      <p><em>No audio candidates.</em></p>"
        blocks.append(
            "  <section class='trial'>\n"
            f"    <h2>{item_id} <small>[{category} | {delivery}]</small></h2>\n"
            f"    <blockquote>{text}</blockquote>\n"
            f"{candidates_html}\n"
            "  </section>"
        )

    trials_html = "\n".join(blocks)
    generated_at = html.escape(str(packet.get("generated_at", "")))
    locale = html.escape(str(packet.get("locale", "enUS")))

    return (
        "<!DOCTYPE html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "  <meta charset='utf-8'>\n"
        "  <title>WOW Voice Remaker — Blind A/B Evaluation Packet</title>\n"
        "  <style>\n"
        "    body { font-family: system-ui, sans-serif; max-width: 960px; "
        "margin: 2rem auto; padding: 0 1rem; }\n"
        "    .trial { border: 1px solid #ccc; border-radius: 6px; "
        "padding: 1rem; margin-bottom: 1.5rem; }\n"
        "    blockquote { margin: 0.5rem 0 1rem; padding: 0.5rem 1rem; "
        "background: #f6f6f6; border-left: 3px solid #555; }\n"
        "    .candidate { display: flex; align-items: center; gap: 0.75rem; "
        "margin: 0.5rem 0; flex-wrap: wrap; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <h1>Blind A/B TTS Evaluation Packet</h1>\n"
        f"  <p>Locale: {locale} | Generated: {generated_at} | Sample IDs are anonymized; "
        "consult the separate <code>unblinding_key.json</code> only after scoring.</p>\n"
        f"{trials_html}\n"
        "</body>\n"
        "</html>\n"
    )


class BakeoffRunner:
    """Executes multi-seed TTS engine bake-offs with signal/ASR QC and blind A/B export."""

    def __init__(
        self,
        *,
        preset: MasteringPreset = CLASSIC_VOICEOVER_MP3_64K,
        asr_provider: ASRProvider | None = None,
        tools: FFmpegTools | None = None,
        min_seeds: int = 3,
    ) -> None:
        if type(min_seeds) is not int or min_seeds < 1:
            raise ValueError(f"min_seeds must be >= 1, got {min_seeds}")
        self.preset = preset
        self.asr_provider = asr_provider
        self.tools = tools or FFmpegTools.resolve()
        self.min_seeds = int(min_seeds)

    def run(
        self,
        *,
        eval_corpus_path: Path | str,
        engines: Mapping[str, TTSProvider],
        output_dir: Path | str,
        watchlist_path: Path | str | None = None,
        seeds: Sequence[int] = DEFAULT_BAKEOFF_SEEDS,
        max_items: int | None = None,
        item_ids: Sequence[str] | None = None,
        packet_salt: str = "wvr-bakeoff-v1",
        max_workers: int | None = None,
    ) -> BakeoffReport:
        """Run evaluation across all configured engines & seeds and emit blind review artifacts."""
        if not engines:
            raise ValueError("BakeoffRunner.run requires at least one TTSProvider engine")
        workers = cpu_worker_count(max_workers)
        if any(type(p) is not SyntheticTTSProvider for p in engines.values()) or (
            self.asr_provider is not None and type(self.asr_provider) is not MockASRProvider
        ):
            if max_workers is not None and max_workers > 1:
                raise ValueError("Parallel evaluation requires built-in synthetic providers")
            workers = 1
        seed_tuple = tuple(validate_seed(seed) for seed in seeds)
        if len(set(seed_tuple)) != len(seed_tuple):
            raise ValueError("Bake-off seeds must be distinct")
        corpus = load_eval_corpus(eval_corpus_path)
        minimum = corpus.get("minimum_generations_per_config", 1)
        if type(minimum) is not int or minimum < 1:
            raise RemakerError("Invalid minimum_generations_per_config")
        required = max(minimum, self.min_seeds)
        if len(seed_tuple) < required:
            raise ValueError(
                f"Bake-off requires at least {required} distinct seeds per engine, "
                f"got {len(seed_tuple)}"
            )
        locale = str(corpus.get("locale") or "enUS")
        raw_items: list[dict[str, Any]] = list(corpus["items"])
        if item_ids is not None:
            wanted = set(item_ids)
            missing = wanted.difference(item["id"] for item in raw_items)
            if missing:
                raise RemakerError(f"Unknown eval item IDs: {sorted(missing)}")
            raw_items = [item for item in raw_items if str(item.get("id")) in wanted]
        if max_items is not None:
            raw_items = raw_items[: max(0, int(max_items))]
        if not raw_items:
            raise RemakerError("No evaluation corpus items selected for bake-off")

        global_watchlist: tuple[str, ...] = (
            load_entity_watchlist(watchlist_path) if watchlist_path is not None else ()
        )

        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        packet_files = (
            "blind_review_packet.json", "blind_review.html", "unblinding_key.json",
            "bakeoff_report.json",
        )
        try:
            if any((out_root / n).exists() or (out_root / n).is_symlink() for n in packet_files):
                raise FileExistsError
            (out_root / "samples").mkdir()
        except FileExistsError:
            # Reserve a separate run even if an earlier evaluation was interrupted.
            out_root = Path(tempfile.mkdtemp(dir=out_root, prefix="run-"))
            (out_root / "samples").mkdir()

        asr_mode = recognition_mode(self.asr_provider)
        redactor = LogRedactor()

        mastering = AudioMasteringPipeline(artifact_store=None, tools=self.tools)
        signal_qc = SignalQCAnalyzer(tools=self.tools)
        text_qc = (
            TextQCAnalyzer(asr_provider=self.asr_provider, watchlist=global_watchlist)
            if self.asr_provider is not None
            else None
        )

        # Assign anonymized deterministic sample IDs in shuffled blind order
        raw_tasks: list[_SampleTask] = []
        for engine_label in sorted(engines.keys()):
            provider = engines[engine_label]
            for item in raw_items:
                item_id = str(item["id"])
                for seed in seed_tuple:
                    blind_sort = sha256_text(f"{packet_salt}|{item_id}|{engine_label}|{seed}")
                    raw_tasks.append((blind_sort, engine_label, provider, item, seed))

        raw_tasks.sort(key=lambda t: t[0])

        workers = min(workers, len(raw_tasks))
        trials_by_item: dict[str, dict[str, Any]] = {}
        for item in raw_items:
            iid = str(item["id"])
            trials_by_item[iid] = {
                "item_id": iid,
                "category": str(item.get("category", "general")),
                "delivery": str(item.get("delivery", "neutral")),
                "text": str(item["text"]),
                "candidates": [],
            }

        with tempfile.TemporaryDirectory(prefix="wvr_bakeoff_") as raw_tmp:
            tmp_dir = Path(raw_tmp)

            def evaluate(task: tuple[int, _SampleTask]) -> BakeoffSampleMetrics:
                idx, (_, engine_label, provider, item, seed) = task
                sample_id = f"S{idx:04d}"
                item_id = str(item["id"])
                category = str(item.get("category", "general"))
                text = str(item["text"])
                delivery_style = str(item.get("delivery", "neutral"))
                archetype = item.get("archetype")
                hints = (
                    {str(k): str(v) for k, v in archetype.items()}
                    if isinstance(archetype, Mapping)
                    else {}
                )
                item_watchlist = tuple(
                    str(w) for w in item.get("watchlist_entities", ()) if isinstance(w, str)
                )
                combined_watchlist = tuple(dict.fromkeys((*item_watchlist, *global_watchlist)))

                raw_wav = tmp_dir / f"{sample_id}.wav"
                delivery_rel = f"samples/{sample_id}.{self.preset.format}"
                delivery_abs = out_root / delivery_rel

                started = time.monotonic()
                try:
                    synth_req = SynthesisRequest(
                        job_id=f"bakeoff-{sample_id}",
                        text=text,
                        locale=locale,
                        voice_profile_id=f"bakeoff-{item_id}",
                        output_wav_path=raw_wav,
                        delivery=DeliveryPlan(style=delivery_style),
                        seed=seed,
                        archetype_hints=hints,
                    )
                    synth_res = provider.synthesize(synth_req)
                    wall_s = max(0.0, time.monotonic() - started)
                    verify_synthesis_result(raw_wav, synth_res)
                    acoustics = _analyze_raw_take(raw_wav, text)

                    master_res = mastering.master_audio(
                        synth_res.output_wav_path,
                        delivery_abs,
                        self.preset,
                        archive=False,
                    )
                    sig_report = signal_qc.analyze(
                        delivery_abs,
                        spoken_text=text,
                        is_mastered=True,
                    )

                    effective_rtf = (
                        synth_res.rtf
                        if synth_res.rtf > 0.0
                        else round(wall_s / max(master_res.duration_ms / 1000.0, 0.001), 4)
                    )

                    wer: float | None = None
                    cer: float | None = None
                    missing_entities: tuple[str, ...] = ()
                    watchlist_referenced = 0
                    watchlist_hits = 0

                    if text_qc is not None:
                        txt_report = text_qc.analyze(
                            delivery_abs,
                            text,
                            locale=locale,
                            watchlist=combined_watchlist,
                        )
                        wer = round(txt_report.wer, 4)
                        cer = round(txt_report.cer, 4)
                        missing_entities = txt_report.missing_entities

                        # Determine how many watch-list entities actually appeared in reference
                        # by comparing reference against an empty hypothesis
                        referenced_terms = check_entity_watchlist(text, "", combined_watchlist)
                        watchlist_referenced = len(referenced_terms)
                        watchlist_hits = max(0, watchlist_referenced - len(missing_entities))

                    metrics = BakeoffSampleMetrics(
                        sample_id=sample_id,
                        engine_id=engine_label,
                        model_revision=provider.model_revision,
                        item_id=item_id,
                        category=category,
                        seed=seed,
                        succeeded=True,
                        error=None,
                        audio_rel_path=delivery_rel,
                        duration_ms=master_res.duration_ms,
                        rtf=effective_rtf,
                        peak_vram_mb=synth_res.peak_vram_mb,
                        measured_lufs=master_res.measured_lufs,
                        measured_true_peak_dbtp=master_res.measured_true_peak_dbtp,
                        signal_qc_passed=sig_report.passed,
                        signal_failed_codes=sig_report.failed_codes,
                        wer=wer,
                        cer=cer,
                        watchlist_referenced=watchlist_referenced,
                        watchlist_hits=watchlist_hits,
                        missing_entities=missing_entities,
                        acoustics=acoustics,
                    )
                except Exception as exc:
                    delivery_abs.unlink(missing_ok=True)
                    metrics = BakeoffSampleMetrics(
                        sample_id=sample_id,
                        engine_id=engine_label,
                        model_revision=getattr(provider, "model_revision", "unknown"),
                        item_id=item_id,
                        category=category,
                        seed=seed,
                        succeeded=False,
                        error=redactor.redact_text(f"{type(exc).__name__}: {exc}"),
                        audio_rel_path=None,
                        duration_ms=0,
                        rtf=0.0,
                        peak_vram_mb=0,
                        measured_lufs=None,
                        measured_true_peak_dbtp=None,
                        signal_qc_passed=False,
                        signal_failed_codes=(),
                        wer=None,
                        cer=None,
                        watchlist_referenced=0,
                        watchlist_hits=0,
                        missing_entities=(),
                    )

                finally:
                    raw_wav.unlink(missing_ok=True)
                return metrics

            # Only the owning thread builds the packet, in the preassigned blind order.
            indexed = enumerate(raw_tasks, start=1)
            if workers == 1:
                sample_metrics = list(map(evaluate, indexed))
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bakeoff") as pool:
                    sample_metrics = list(pool.map(evaluate, indexed))

        for sample in sample_metrics:
            if sample.succeeded:
                trials_by_item[sample.item_id]["candidates"].append(
                    {
                        "sample_id": sample.sample_id,
                        "audio_rel_path": sample.audio_rel_path,
                        "duration_ms": sample.duration_ms,
                    }
                )

        # Compute per-engine aggregate summaries
        summaries: list[BakeoffEngineSummary] = []
        texts = {str(item["id"]): str(item["text"]) for item in raw_items}
        for engine_label in sorted(engines.keys()):
            eng_samples = [s for s in sample_metrics if s.engine_id == engine_label]
            total = len(eng_samples)
            ok = [s for s in eng_samples if s.succeeded]
            succeeded_n = len(ok)
            failed_n = total - succeeded_n
            failure_rate = round(failed_n / total, 4) if total > 0 else 0.0

            sig_passed = sum(1 for s in ok if s.signal_qc_passed)
            sig_pass_rate = round(sig_passed / succeeded_n, 4) if succeeded_n > 0 else 0.0

            mean_rtf = _mean_or_none([s.rtf for s in ok])
            max_vram = max((s.peak_vram_mb for s in ok), default=0)
            mean_lufs = _mean_or_none([s.measured_lufs for s in ok if s.measured_lufs is not None])
            mean_tp = _mean_or_none(
                [s.measured_true_peak_dbtp for s in ok if s.measured_true_peak_dbtp is not None]
            )
            mean_wer = _mean_or_none([s.wer for s in ok if s.wer is not None])
            mean_cer = _mean_or_none([s.cer for s in ok if s.cer is not None])

            total_ref_entities = sum(s.watchlist_referenced for s in ok)
            total_hit_entities = sum(s.watchlist_hits for s in ok)
            wl_rate = (
                round(total_hit_entities / total_ref_entities, 4) if total_ref_entities else None
            )

            summaries.append(
                BakeoffEngineSummary(
                    engine_id=engine_label,
                    model_revision=engines[engine_label].model_revision,
                    total_runs=total,
                    succeeded_runs=succeeded_n,
                    failed_runs=failed_n,
                    failure_rate=failure_rate,
                    signal_qc_pass_rate=sig_pass_rate,
                    mean_rtf=mean_rtf,
                    max_peak_vram_mb=max_vram,
                    mean_lufs=mean_lufs,
                    mean_true_peak_dbtp=mean_tp,
                    mean_wer=mean_wer,
                    mean_cer=mean_cer,
                    watchlist_hit_rate=wl_rate,
                    acoustics=_summarize_acoustics(ok, texts),
                )
            )

        generated_at = utc_now_iso()

        # Write strictly anonymized blind JSON & HTML packet (ZERO engine names/seeds)
        blind_packet = {
            "schema_version": "1.0",
            "blind": True,
            "locale": locale,
            "generated_at": generated_at,
            "trials": [trials_by_item[str(item["id"])] for item in raw_items],
        }
        blind_json_path = out_root / "blind_review_packet.json"
        blind_json_path.write_text(
            json.dumps(blind_packet, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        blind_html_path = out_root / "blind_review.html"
        blind_html_path.write_text(_render_blind_html(blind_packet), encoding="utf-8")

        # Write separate unblinding key
        unblinding_key = {
            "schema_version": "1.0",
            "generated_at": generated_at,
            "seeds": list(seed_tuple),
            "asr_mode": asr_mode,
            "engine_summaries": [s.to_dict() for s in summaries],
            "samples": {s.sample_id: s.to_dict() for s in sample_metrics},
        }
        unblinding_key_path = out_root / "unblinding_key.json"
        unblinding_key_path.write_text(
            json.dumps(unblinding_key, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        report_json_path = out_root / "bakeoff_report.json"
        report = BakeoffReport(
            output_dir=out_root,
            blind_json_path=blind_json_path,
            blind_html_path=blind_html_path,
            unblinding_key_path=unblinding_key_path,
            report_json_path=report_json_path,
            seeds=seed_tuple,
            item_count=len(raw_items),
            engine_summaries=tuple(summaries),
            samples=tuple(sample_metrics),
            generated_at=generated_at,
            asr_mode=asr_mode,
            cpu_workers=workers,
        )
        report_json_path.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report


__all__ = [
    "BakeoffEngineSummary",
    "BakeoffReport",
    "BakeoffRunner",
    "BakeoffSampleMetrics",
    "DEFAULT_BAKEOFF_SEEDS",
    "load_entity_watchlist",
    "load_eval_corpus",
]
