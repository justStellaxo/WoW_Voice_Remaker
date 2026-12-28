"""One definition of a model directory and a complete, verified local installation."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

from wow_voice_remaker.domain import (
    ConfigError,
    ModelRecipe,
    SecurityError,
    sha256_file,
    sha256_text,
    strict_json_loads,
)
from wow_voice_remaker.security.paths import is_link, portable_name

WEIGHT_EXTENSIONS = frozenset({".safetensors", ".bin", ".gguf", ".onnx"})
RECEIPT_NAME = "provision_receipt.json"
WHISPER_RECIPE_ID = "faster-whisper-large-v3-turbo"
WHISPER_FILES = frozenset({
    "config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"
})

_MOSS_FILES = frozenset({
    "chat_template.jinja", "config.json", "configuration_moss_tts.py", "merges.txt",
    "modeling_moss_tts.py", "processing_moss_tts.py", "processor_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json",
})
_MOSS_CODEC_FILES = frozenset({
    "config.json", "configuration_moss_audio_tokenizer.py", "model.safetensors.index.json",
    "modeling_moss_audio_tokenizer.py",
})


def _shards(count: int) -> frozenset[str]:
    return frozenset(
        f"model-{number:05d}-of-{count:05d}.safetensors" for number in range(1, count + 1)
    )


# Files whose absence would make an engine fail or look for a hosted copy.
OFFLINE_FILES: dict[str, frozenset[str]] = {
    WHISPER_RECIPE_ID: WHISPER_FILES,
    "moss-tts-local-v1.5": _MOSS_FILES
    | {"gpt2_decoder.py", "model.safetensors", "qwen3_decoder.py"},
    "moss-tts-8b-v1.5": _MOSS_FILES | _shards(4) | {
        "inference_utils.py", "model.safetensors.index.json",
        "tts_robust_normalizer_single_script.py",
    },
    "moss-voice-generator": _MOSS_FILES | {"inference_utils.py", "model.safetensors"},
    "moss-audio-tokenizer-v2": _MOSS_CODEC_FILES | _shards(3),
    "moss-audio-tokenizer": _MOSS_CODEC_FILES | _shards(2),
    "omnivoice": frozenset({
        "audio_tokenizer/config.json", "audio_tokenizer/model.safetensors",
        "audio_tokenizer/preprocessor_config.json", "chat_template.jinja", "config.json",
        "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    }),
}


def require_offline_files(recipe: ModelRecipe, paths: set[str]) -> None:
    """Keep bundled workers from falling back to hosted files."""
    missing = OFFLINE_FILES.get(recipe.id, frozenset()) - paths
    if missing:
        raise SecurityError(
            f"Missing files for offline use of {recipe.id}: {', '.join(sorted(missing))}"
        )


def model_file_path(root: Path, relative: str) -> Path:
    """Resolve portable paths without accepting links or ambiguous Windows names."""
    if not isinstance(relative, str) or not relative.strip():
        raise SecurityError("A model file path is required")
    current = root
    for part in relative.split("/"):
        if not portable_name(part):
            raise SecurityError(f"Invalid model path component: {part!r}")
        current /= part
        if is_link(current):
            raise SecurityError(f"Refusing to use a linked model path: {relative!r}")
    if not current.resolve().is_relative_to(root.resolve()):
        raise SecurityError("Model file path is outside the install directory")
    return current


def model_directory(root: Path, recipe: ModelRecipe, revision: str) -> Path:
    """Use a single directory per revision, including refs containing slashes."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", recipe.id):
        raise SecurityError("Invalid model recipe identifier")
    if (
        not isinstance(revision, str)
        or any(p in ("", ".", "..") for p in revision.split("/"))
        or any(c in revision for c in "\\\x00:")
    ):
        raise SecurityError("Invalid model revision")
    return model_file_path(root, f"{recipe.id}/{quote(revision, safe='')}")


@contextmanager
def model_installation_lock(folder: Path, *, reading: bool = False) -> Iterator[None]:
    """Keep a model revision stable during use and serialize its installers."""
    if not reading:
        folder.parent.mkdir(parents=True, exist_ok=True)
    lock = model_file_path(folder.parent, f".install-{sha256_text(folder.name.casefold())}.sqlite3")
    if reading and not lock.exists() and not os.access(folder.parent, os.W_OK):
        # Older installations may live on a read-only volume without a lock file.
        yield
        return
    try:
        if reading and lock.exists():
            db = sqlite3.connect(
                lock.resolve().as_uri() + "?mode=ro", uri=True, timeout=0, isolation_level=None,
            )
        else:
            db = sqlite3.connect(lock, timeout=0, isolation_level=None)
    except sqlite3.Error as exc:
        raise ConfigError("Cannot open model installation lock") from exc
    with closing(db):
        try:
            if reading:
                db.execute("BEGIN")
                db.execute("SELECT COUNT(*) FROM sqlite_schema").fetchone()
            else:
                db.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error as exc:
            raise ConfigError("Cannot lock the model revision. It may be busy.") from exc
        yield


@lru_cache(maxsize=2048)
def _file_digest(path: Path, identity: tuple[int, ...]) -> str:
    # Each preset and model card can reference the same multi-gigabyte file.
    # Cache only while both its identity and filesystem timestamps are unchanged.
    return sha256_file(path)


def has_verified_receipt(recipe: ModelRecipe, models_root: Path) -> bool:
    """Validate the configured revision, consent, weight files, sizes and digests."""
    revision = recipe.download_revision or "main"
    try:
        folder = model_directory(models_root.resolve(), recipe, revision)
        receipt = model_file_path(folder, RECEIPT_NAME)
        if not receipt.is_file():
            return False
        data = strict_json_loads(receipt.read_text("utf-8"))
        if (
            not isinstance(data, dict) or data.get("schema_version") != "1.0"
            or data.get("status") != "verified" or data.get("recipe_id") != recipe.id
            or data.get("revision") != revision
            or data.get("model_identifier") != recipe.model_identifier
            or not isinstance(data.get("files"), list)
            or type(data.get("total_bytes")) is not int
            or not isinstance(data.get("license"), dict)
            or data["license"].get("license_id") != recipe.license_id
            or data["license"].get("license_accepted") is not True
            or (recipe.requires_remote_code
                and data["license"].get("remote_code_acknowledged") is not True)
        ):
            return False
        seen: set[str] = set()
        nonempty: set[str] = set()
        total = 0
        has_weights = False
        for item in data["files"]:
            if not isinstance(item, dict):
                return False
            relative = item.get("path")
            path = model_file_path(folder, relative)
            if relative.casefold() in seen or not path.is_file() or path == receipt:
                return False
            seen.add(relative.casefold())
            stat = path.stat()
            if type(item.get("size")) is not int or stat.st_size != item["size"]:
                return False
            if stat.st_size > 0:
                nonempty.add(relative)
            key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            digest = sha256_file(path) if stat.st_size < 1024**2 else _file_digest(path, key)
            if digest != item.get("sha256"):
                return False
            has_weights |= path.suffix.lower() in WEIGHT_EXTENSIONS and stat.st_size > 0
            total += stat.st_size
        require_offline_files(recipe, nonempty)
        return has_weights and total == data.get("total_bytes")
    except (OSError, RuntimeError, ValueError, SecurityError):
        return False
