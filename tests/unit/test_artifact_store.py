"""Unit tests for the content-addressed SHA-256 ArtifactStore."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from wow_voice_remaker.domain import SecurityError, sha256_bytes
from wow_voice_remaker.storage import ArtifactStore


class TestArtifactStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.data_dir = self.root / "data"
        self.store = ArtifactStore(self.data_dir)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_store_bytes_atomic_layout_and_no_tmp_files(self) -> None:
        payload = b"RIFF\x24\x00\x00\x00WAVEfmt synthetic-audio"
        expected_hash = sha256_bytes(payload)

        stored = self.store.store_bytes("masters", payload, ".WAV")
        self.assertEqual(stored.kind, "masters")
        self.assertEqual(stored.ext, "wav")
        self.assertEqual(stored.sha256, expected_hash)
        self.assertEqual(stored.byte_size, len(payload))
        self.assertFalse(stored.deduplicated)
        self.assertEqual(stored.rel_path, f"masters/{expected_hash[:2]}/{expected_hash}.wav")
        self.assertTrue(stored.abs_path.is_file())
        self.assertEqual(stored.abs_path.read_bytes(), payload)

        # Ensure no leftover .tmp-* files exist anywhere under data_dir.
        leftovers = [p for p in self.data_dir.rglob(".tmp-*")]
        self.assertEqual(leftovers, [])

    def test_store_bytes_deduplicates_identical_content(self) -> None:
        payload = b"deterministic-voice-master-bytes"
        first = self.store.store_bytes("delivery", payload, "mp3")
        second = self.store.store_bytes("delivery", payload, "mp3")

        self.assertFalse(first.deduplicated)
        self.assertTrue(second.deduplicated)
        self.assertEqual(first.rel_path, second.rel_path)
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(first.abs_path, second.abs_path)

    def test_store_file_copies_hashes_and_deduplicates(self) -> None:
        src = self.root / "sample_ref.flac"
        payload = b"fLaC\x00\x00\x00\x22synthetic-reference-clip"
        src.write_bytes(payload)

        first = self.store.store_file("references", src)
        self.assertEqual(first.ext, "flac")
        self.assertEqual(first.sha256, sha256_bytes(payload))
        self.assertEqual(first.byte_size, len(payload))
        self.assertFalse(first.deduplicated)
        self.assertEqual(first.abs_path.read_bytes(), payload)

        second = self.store.store_file("references", src, ext="FLAC")
        self.assertTrue(second.deduplicated)
        self.assertEqual(second.rel_path, first.rel_path)

        with self.assertRaises(FileNotFoundError):
            self.store.store_file("raw", self.root / "does_not_exist.csv")

    def test_invalid_kind_and_unsafe_extension_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.store.store_bytes("exports", b"abc", "wav")
        with self.assertRaises(SecurityError):
            self.store.store_bytes("masters", b"abc", "../wav")
        with self.assertRaises(SecurityError):
            self.store.store_bytes("masters", b"abc", "wav/evil")

    def test_verify_detects_intact_tampered_and_missing_files(self) -> None:
        stored = self.store.store_bytes("masters", b"original-clean-samples", "wav")
        self.assertTrue(self.store.verify(stored.rel_path, stored.sha256))
        self.assertTrue(self.store.verify(stored.rel_path, stored.sha256.upper()))
        self.assertFalse(self.store.verify(stored.rel_path, "0" * 64))

        # Tamper with file bytes on disk.
        stored.abs_path.write_bytes(b"corrupted-tampered-bytes")
        self.assertFalse(self.store.verify(stored.rel_path, stored.sha256))

        # Missing file returns False.
        self.assertFalse(self.store.verify("masters/aa/" + "a" * 64 + ".wav", "a" * 64))

    def test_resolve_path_rejects_traversal_and_symlink_escape(self) -> None:
        stored = self.store.store_bytes("cache", b"prompt-data", "bin")
        self.assertEqual(self.store.resolve_path(stored.rel_path), stored.abs_path)

        malicious_paths = [
            "",
            "../outside.txt",
            "masters/../../outside.txt",
            "masters\\..\\..\\outside.txt",
            "/etc/passwd",
            "\\Windows\\System32\\cmd.exe",
            "C:\\evil\\file.wav",
            "\\\\server\\share\\file.wav",
            "masters/ab/\x00evil.wav",
            ".",
        ]
        for bad_path in malicious_paths:
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(SecurityError):
                    self.store.resolve_path(bad_path)
                with self.assertRaises(SecurityError):
                    self.store.verify(bad_path, "0" * 64)

        # Symlink inside data_dir escaping outside data_dir must also be rejected.
        outside_file = self.root / "secret_outside.txt"
        outside_file.write_text("do not expose", encoding="utf-8")
        link_dir = self.data_dir / "raw"
        link_dir.mkdir(parents=True, exist_ok=True)
        escape_link = link_dir / "escape.txt"
        try:
            os.symlink(outside_file, escape_link)
        except OSError:
            self.skipTest("Symlinks not supported in this environment")
        with self.assertRaises(SecurityError):
            self.store.resolve_path("raw/escape.txt")

    def test_writes_and_cleanup_refuse_linked_directories(self) -> None:
        outside = self.root / "other-project"
        outside.mkdir()
        source = outside / "original.wav"
        source.write_bytes(b"untouched")
        self.data_dir.mkdir(exist_ok=True)
        try:
            (self.data_dir / "masters").symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("Directory symlinks unavailable")
        with self.assertRaises(SecurityError):
            self.store.store_bytes("masters", b"sample", "wav")
        with self.assertRaises(SecurityError):
            self.store.store_file("masters", source)
        with self.assertRaises(SecurityError):
            self.store.cleanup_orphans("masters", set())
        self.assertEqual(list(outside.iterdir()), [source])
        self.assertEqual(source.read_bytes(), b"untouched")

    def test_cleanup_only_removes_files_owned_by_store(self) -> None:
        orphan = self.store.store_bytes("references", b"unused", "wav")
        note = orphan.abs_path.parent / "review.txt"
        source = self.data_dir / "references" / "original.wav"
        note.write_bytes(b"notes")
        source.write_bytes(b"reference")
        self.assertEqual(self.store.cleanup_orphans("references", set()), [orphan.rel_path])
        self.assertEqual(note.read_bytes(), b"notes")
        self.assertEqual(source.read_bytes(), b"reference")

    def test_cleanup_orphans_removes_unreferenced_and_tmp_files(self) -> None:
        keep = self.store.store_bytes("masters", b"keep-this-master", "wav")
        orphan = self.store.store_bytes("masters", b"orphan-master", "wav")
        other_kind = self.store.store_bytes("delivery", b"other-kind-file", "mp3")

        # Drop leftover .tmp-* files in both kind root and shard directory.
        root_tmp = self.data_dir / "masters" / ".tmp-aborted1"
        root_tmp.write_bytes(b"partial")
        shard_tmp = keep.abs_path.parent / ".tmp-aborted2"
        shard_tmp.write_bytes(b"partial")

        removed = self.store.cleanup_orphans("masters", {keep.rel_path})
        self.assertIn(orphan.rel_path, removed)
        self.assertIn("masters/.tmp-aborted1", removed)
        self.assertIn(f"masters/{keep.sha256[:2]}/.tmp-aborted2", removed)
        self.assertNotIn(keep.rel_path, removed)

        self.assertTrue(keep.abs_path.is_file())
        self.assertFalse(orphan.abs_path.exists())
        self.assertFalse(root_tmp.exists())
        self.assertFalse(shard_tmp.exists())
        # Other kinds must remain untouched.
        self.assertTrue(other_kind.abs_path.is_file())


if __name__ == "__main__":
    unittest.main()
