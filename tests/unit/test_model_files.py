"""Model downloads and the installed indicator use an isolated, in-memory Hub fixture."""

from __future__ import annotations

import io
import json
import os
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tests.helpers import temp_dir
from wow_voice_remaker.cookbook.downloader import (
    HF_TOKEN_SECRET_KEY,
    DownloadCancelledError,
    HuggingFaceProvisioner,
    load_cookbook_state,
    save_cookbook_state,
)
from wow_voice_remaker.cookbook.matcher import is_recipe_installed
from wow_voice_remaker.cookbook.model_files import OFFLINE_FILES, model_installation_lock
from wow_voice_remaker.domain import (
    ConfigError,
    ProvenanceError,
    RemakerError,
    SecurityError,
    sha256_bytes,
)
from wow_voice_remaker.security.secrets import MemorySecretStore


class Response(io.BytesIO):
    def __init__(self, content: bytes, **headers: str):
        super().__init__(content)
        self.headers = headers
        self.status = 200


class TestModelFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.root = self.enterContext(temp_dir("wvr_models_"))
        self.models = self.root / "models"
        self.loader = HuggingFaceProvisioner(
            models_root=self.models, secret_store=MemorySecretStore(),
        )
        self.recipe = self.loader.registry.get("ming-3.0-tts-0.5b")
        self.payload = b"synthetic fixture"
        self.entry = {
            "path": "model.safetensors", "size": len(self.payload),
            "sha256": sha256_bytes(self.payload),
        }
        self.tree = [self.entry]
        self.http = self.enterContext(patch("urllib.request.urlopen", side_effect=self._response))

    def _response(self, request, **kwargs):
        if "/tree/" in request.full_url:
            return Response(json.dumps(self.tree).encode())
        return Response(self.payload)

    def _provision(self, **args):
        return self.loader.provision_recipe(self.recipe, license_accepted=True, **args)

    def test_whisper_requires_all_offline_files_including_the_tokenizer(self) -> None:
        self.recipe = self.loader.registry.get("faster-whisper-large-v3-turbo")
        paths = ["config.json", "model.bin", "preprocessor_config.json",
                 "tokenizer.json", "vocabulary.json"]
        for missing in paths:
            self.tree = [dict(self.entry, path=path) for path in paths if path != missing]
            with self.subTest(missing=missing), self.assertRaises(SecurityError):
                self._provision(dry_run=True)
        self.tree = [dict(self.entry, path=path) for path in paths]
        result = self._provision()
        self.assertTrue(is_recipe_installed(self.recipe, self.models))
        receipt = result.target_dir / "provision_receipt.json"
        data = json.loads(receipt.read_text("utf-8"))
        data["files"] = [rec for rec in data["files"] if rec["path"] != "tokenizer.json"]
        data["total_bytes"] -= len(self.payload)
        receipt.write_text(json.dumps(data), "utf-8")
        self.assertFalse(is_recipe_installed(self.recipe, self.models))

    def test_moss_and_omnivoice_need_their_code_templates_and_pinned_revision(self) -> None:
        for recipe_id in ("moss-tts-8b-v1.5", "moss-audio-tokenizer-v2", "omnivoice"):
            self.recipe = self.loader.registry.get(recipe_id)
            consent = {"remote_code_acknowledged": self.recipe.requires_remote_code}
            paths = sorted(OFFLINE_FILES[recipe_id])
            with self.subTest(recipe=recipe_id):
                self.tree = [dict(self.entry, path=path) for path in paths[1:]]
                with self.assertRaisesRegex(SecurityError, paths[0]):
                    self._provision(dry_run=True, **consent)
                self.tree = [dict(self.entry, path=path) for path in paths]
                if self.recipe.requires_remote_code:
                    with self.assertRaises(ProvenanceError):
                        self._provision()
                result = self._provision(**consent)
                self.assertEqual(result.target_dir.name, self.recipe.download_revision)
                for path in paths:
                    self.assertTrue((result.target_dir / path).is_file(), path)
                self.assertTrue(is_recipe_installed(self.recipe, self.models))

    def test_receipt_rejects_duplicate_consent_and_boolean_file_sizes(self) -> None:
        self.payload = b"x"
        self.tree = [{"path": "model.bin", "size": 1}]
        result = self._provision()
        receipt = result.target_dir / "provision_receipt.json"
        saved = receipt.read_text("utf-8")
        for old, new in [
            ('"license_accepted": true', '"license_accepted": false, "license_accepted": true'),
            ('"size": 1', '"size": true'),
            ('"total_bytes": 1', '"total_bytes": true'),
        ]:
            with self.subTest(field=old):
                self.assertIn(old, saved)
                receipt.write_text(saved.replace(old, new), "utf-8")
                self.assertFalse(is_recipe_installed(self.recipe, self.models))

    def test_receipt_must_match_files_and_revision(self) -> None:
        result = self._provision()
        self.assertTrue(is_recipe_installed(self.recipe, self.models))
        different = replace(self.recipe, download_revision="v2")
        self.assertFalse(is_recipe_installed(different, self.models))
        other = replace(self.recipe, model_identifier="sample/other")
        self.assertFalse(is_recipe_installed(other, self.models))
        model = result.target_dir / "model.safetensors"
        model.write_bytes(b"x" * len(self.payload))
        self.assertFalse(is_recipe_installed(self.recipe, self.models))
        self.assertEqual(self._provision().downloaded_files, 1)
        self.assertTrue(is_recipe_installed(self.recipe, self.models))
        model.unlink()
        self.assertFalse(is_recipe_installed(self.recipe, self.models))

    def test_empty_or_metadata_only_tree_never_counts_as_installed(self) -> None:
        for tree in ([], [{"path": "config.json", "size": len(self.payload)}]):
            self.tree = tree
            with self.subTest(tree=tree), self.assertRaises(RemakerError):
                self._provision()
        self.assertFalse(is_recipe_installed(self.recipe, self.models))

    def test_external_runtime_instructions_are_not_weight_verification(self) -> None:
        external = self.loader.registry.get("qwen3.8-27b-q4")
        result = self.loader.provision_recipe(external, license_accepted=True)
        self.assertTrue(result.external_runtime_note)
        self.assertFalse(is_recipe_installed(external, self.models))
        self.http.assert_not_called()

    def test_failed_or_cancelled_refresh_keeps_the_whole_model(self) -> None:
        original = self.payload
        self.tree.append({"path": "config.json", "size": len(original)})
        first = self._provision()
        folder = first.target_dir
        marker = folder / "local-note.txt"
        marker.write_text("keep", "utf-8")
        previous = {p.name: p.read_bytes() for p in folder.iterdir()}
        self.payload = b"z" * len(original)
        self.entry["sha256"] = sha256_bytes(b"incomplete")
        for cancel in (False, True):
            event = threading.Event()
            observations = []

            def progress(update, observations=observations, cancel=cancel, event=event):
                if update.status == "verifying" and update.files_done == 1:
                    observations.append(is_recipe_installed(self.recipe, self.models))
                    if cancel:
                        event.set()

            with self.subTest(cancel=cancel):
                with self.assertRaises(DownloadCancelledError if cancel else SecurityError):
                    self._provision(cancel_event=event, progress_callback=progress)
                self.assertEqual(observations, [True])
                self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, previous)
                self.assertTrue(is_recipe_installed(self.recipe, self.models))
        self.entry["sha256"] = sha256_bytes(self.payload)
        self._provision()
        self.assertEqual((folder / "config.json").read_bytes(), self.payload)
        self.assertEqual((folder / "model.safetensors").read_bytes(), self.payload)
        self.assertEqual(marker.read_text("utf-8"), "keep")
        self.assertTrue(is_recipe_installed(self.recipe, self.models))

    def test_receipt_write_failure_restores_every_previous_file(self) -> None:
        self.tree.append({"path": "config.json", "size": len(self.payload)})
        folder = self._provision().target_dir
        old = {p.name: p.read_bytes() for p in folder.iterdir()}
        self.payload = b"R" * len(self.payload)
        self.entry["sha256"] = sha256_bytes(self.payload)
        real_replace = os.replace

        def fail_receipt(src, dst):
            if Path(dst) == folder / "provision_receipt.json":
                raise OSError("receipt busy")
            return real_replace(src, dst)

        with patch("os.replace", side_effect=fail_receipt), self.assertRaisesRegex(
            (OSError, RemakerError), "receipt busy"
        ):
            self._provision()
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, old)
        self.assertTrue(is_recipe_installed(self.recipe, self.models))

    def test_interleaved_download_cannot_share_partials_or_replace_an_active_model(self) -> None:
        folder = self._provision().target_dir
        previous = (folder / "model.safetensors").read_bytes()
        self.payload = b"v" * len(previous)
        self.entry["sha256"] = sha256_bytes(self.payload)
        with model_installation_lock(folder, reading=True):
            with self.assertRaisesRegex(ConfigError, "busy"):
                self._provision()
            self.assertEqual((folder / "model.safetensors").read_bytes(), previous)

        calls = []

        def reenter(update):
            if update.status == "downloading" and not calls:
                calls.append(update.current_file)
                with self.assertRaisesRegex(ConfigError, "busy"):
                    self._provision()
                with self.assertRaisesRegex(ConfigError, "busy"):
                    with model_installation_lock(folder, reading=True):
                        self.fail("model opened during refresh")

        self._provision(progress_callback=reenter)
        self.assertEqual(calls, ["model.safetensors"])
        self.assertEqual((folder / "model.safetensors").read_bytes(), self.payload)
        self.assertTrue(is_recipe_installed(self.recipe, self.models))

    def test_refresh_retires_only_unmodified_files_from_previous_receipt(self) -> None:
        self.tree.extend([
            {**self.entry, "path": "model.safetensors.index.json"},
            {**self.entry, "path": "generation_config.json"},
            {**self.entry, "path": "README.md"},
        ])
        folder = self._provision().target_dir
        old = folder / "model.safetensors"
        index = folder / "model.safetensors.index.json"
        note = folder / "README.md"
        note.write_text("custom notes", "utf-8")
        edited = folder / "generation_config.json"
        edited.write_bytes(b"x" * len(self.payload))
        local = folder / "my-settings.json"
        local.write_text("{}", "utf-8")
        self.tree = [{**self.entry, "path": "weights/model.bin"}]
        with (
            patch("wow_voice_remaker.cookbook.downloader._atomic_write_json",
                  side_effect=OSError("test receipt failure")),
            self.assertRaisesRegex(OSError, "test receipt failure"),
        ):
            self._provision()
        self.assertEqual(old.read_bytes(), self.payload)
        self.assertEqual(index.read_bytes(), self.payload)
        self.assertFalse((folder / "weights/model.bin").exists())
        self._provision()
        self.assertFalse(old.exists())
        self.assertFalse(index.exists())
        self.assertEqual((folder / "weights/model.bin").read_bytes(), self.payload)
        self.assertEqual(note.read_text("utf-8"), "custom notes")
        self.assertEqual(edited.read_bytes(), b"x" * len(self.payload))
        self.assertEqual(local.read_text("utf-8"), "{}")
        self.assertTrue(is_recipe_installed(self.recipe, self.models))

    def test_wrong_size_without_remote_digest_keeps_previous_model(self) -> None:
        result = self._provision()
        original = self.payload
        self.payload = b"short"
        self.tree = [{"path": "model.safetensors", "size": 500}]
        with self.assertRaises(SecurityError):
            self._provision()
        self.assertEqual((result.target_dir / "model.safetensors").read_bytes(), original)
        self.assertFalse(list(self.models.rglob("*.part")))

    def test_moving_revision_refreshes_files_without_remote_hash(self) -> None:
        self.tree = [{"path": "model.safetensors", "size": len(self.payload)}]
        self._provision()
        self.payload = b"z" * len(self.payload)
        result = self._provision()
        self.assertEqual((result.target_dir / "model.safetensors").read_bytes(), self.payload)

    def test_resume_validates_range_and_combined_digest(self) -> None:
        folder = self.models / self.recipe.id / "main"
        folder.mkdir(parents=True)
        partial = folder / "model.safetensors.part"
        partial.write_bytes(self.payload[:3])
        data = Response(self.payload[3:])
        data.status = 206
        size = len(self.payload)
        data.headers["Content-Range"] = f"bytes 3-{size-1}/{size}"
        self.http.side_effect = [Response(json.dumps(self.tree).encode()), data]
        self.assertEqual(self._provision().downloaded_files, 1)
        self.assertEqual(self.http.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual((folder / "model.safetensors").read_bytes(), self.payload)
        self.assertFalse(partial.exists())

    def test_partial_preset_does_not_change_project(self) -> None:
        result = self.loader.provision_cookbook_preset(
            "rtx4090-balanced-fantasy", selected_recipe_ids=[self.recipe.id],
            project_root=self.root, license_accepted=True,
        )
        self.assertEqual(len(result.results), 1)
        self.assertIsNone(load_cookbook_state(self.root))

    def test_model_directory_must_stay_inside_models_root(self) -> None:
        self.models.mkdir()
        target = self.root / "other"
        target.mkdir()
        try:
            (self.models / self.recipe.id).symlink_to(target, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory links unavailable: {exc}")
        with self.assertRaises(SecurityError):
            self._provision()
        self.http.assert_not_called()
        self.assertFalse(list(target.iterdir()))

    def test_paged_tree_keeps_both_files_and_hub_auth_on_initial_request(self) -> None:
        self.loader.secret_store.set_secret(HF_TOKEN_SECRET_KEY, "fixture-only")
        self.http.side_effect = [
            Response(b'[{"path":"config.json","size":2}]', Link='<?page=2>; rel="next"'),
            Response(json.dumps([self.entry]).encode()), Response(b"{}"), Response(self.payload),
        ]
        result = self._provision()
        self.assertEqual(len(result.files), 2)
        for call in self.http.call_args_list:
            request = call.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer fixture-only")
            self.assertNotIn("Authorization", request.headers)

    def test_rejects_bad_revision_and_ambiguous_names_before_downloading(self) -> None:
        for revision in ("..", "../another", "bad\\branch"):
            with self.subTest(revision=revision), self.assertRaises(SecurityError):
                self._provision(revision=revision)
        self.http.assert_not_called()
        for name in ("MODEL.safetensors", "provision_receipt.json"):
            self.tree = [self.entry, {**self.entry, "path": name}]
            with self.subTest(name=name), self.assertRaises(SecurityError):
                self._provision()
        self.assertFalse(self.models.exists())

    def test_unverified_consent_and_runtime_state(self) -> None:
        with self.assertRaises(ProvenanceError):
            self.loader.provision_recipe(self.recipe, license_accepted="false")
        save_cookbook_state(self.root, {"nested": [{"hf_token": "fixture-only", "ok": 1}]})
        self.assertEqual(load_cookbook_state(self.root), {"nested": [{"ok": 1}]})
