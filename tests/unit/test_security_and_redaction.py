"""Unit tests for safe archive extraction, SecretStore backends, and LogRedactor."""

from __future__ import annotations

import io
import logging
import os
import stat
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from wow_voice_remaker.domain import ArchiveSecurityError
from wow_voice_remaker.security import (
    EnvSecretStore,
    LogRedactor,
    MemorySecretStore,
    extract_tar_safely,
    extract_zip_safely,
)


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class TestArchiveSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        self.dest = self.root / "extracted"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _make_zip(self, name: str, entries: list[tuple[str | zipfile.ZipInfo, bytes]]) -> Path:
        path = self.root / name
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item, payload in entries:
                zf.writestr(item, payload)
        return path

    def _make_tar(
        self,
        name: str,
        entries: list[tuple[tarfile.TarInfo, bytes | None]],
    ) -> Path:
        path = self.root / name
        with tarfile.open(path, "w:gz") as tf:
            for info, payload in entries:
                if payload is not None:
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
                else:
                    tf.addfile(info)
        return path

    def test_valid_zip_and_tar_extract_cleanly(self) -> None:
        zpath = self._make_zip(
            "clean.zip",
            [
                ("corpus/data.csv", b"id,text\n1,Hello\n"),
                ("corpus/nested/meta.json", b'{"version":1}'),
            ],
        )
        out_zip = self.root / "out_zip"
        files = extract_zip_safely(zpath, out_zip)
        self.assertEqual(len(files), 2)
        self.assertEqual((out_zip / "corpus/data.csv").read_bytes(), b"id,text\n1,Hello\n")
        self.assertEqual((out_zip / "corpus/nested/meta.json").read_bytes(), b'{"version":1}')

        dir_info = tarfile.TarInfo("./")
        dir_info.type = tarfile.DIRTYPE
        file_info = tarfile.TarInfo("./corpus/data.csv")
        tpath = self._make_tar("clean.tar.gz", [(dir_info, None), (file_info, b"ok")])
        out_tar = self.root / "out_tar"
        tar_files = extract_tar_safely(tpath, out_tar)
        self.assertEqual(len(tar_files), 1)
        self.assertEqual((out_tar / "corpus/data.csv").read_bytes(), b"ok")

    def test_extraction_never_overwrites_existing_files(self) -> None:
        entries = [("new.txt", b"new"), ("existing.txt", b"replacement")]
        archives = [
            (extract_zip_safely, self._make_zip("files.zip", entries)),
            (extract_tar_safely, self._make_tar(
                "files.tar.gz", [(tarfile.TarInfo(key), value) for key, value in entries]
            )),
        ]
        for extract, archive in archives:
            with self.subTest(archive=archive):
                dest = self.root / f"{archive.name}_dest"
                dest.mkdir()
                previous = dest / "existing.txt"
                previous.write_bytes(b"original")
                with self.assertRaises(ArchiveSecurityError):
                    extract(archive, dest)
                self.assertEqual(previous.read_bytes(), b"original")
                self.assertEqual(list(dest.iterdir()), [previous])

    def test_extraction_rejects_nonportable_and_conflicting_names(self) -> None:
        for index, paths in enumerate((
            ("VOICE.wav", "voice.wav"), ("file", "file/child"),
            ("folder/file", "folder/./file"), ("notes:extra",),
            ("NUL.txt",), ("data./name.txt",),
        )):
            entries = [(key, b"example") for key in paths]
            zpath = self._make_zip(f"alias{index}.zip", entries)
            tpath = self._make_tar(
                f"alias{index}.tar.gz", [(tarfile.TarInfo(k), v) for k, v in entries]
            )
            for extract, archive in ((extract_zip_safely, zpath), (extract_tar_safely, tpath)):
                with self.subTest(archive=archive):
                    dest = self.root / f"{archive.name}_dest"
                    with self.assertRaises(ArchiveSecurityError):
                        extract(archive, dest)
                    self.assertFalse(list(dest.rglob("*")))

    def test_zip_rejects_traversal_absolute_windows_and_unc_paths(self) -> None:
        bad_names = [
            "../evil.txt",
            "nested/../../evil.txt",
            "nested\\..\\..\\evil.txt",
            "/etc/passwd",
            "C:\\Windows\\evil.txt",
            "C:/evil.txt",
            "\\\\server\\share\\evil.txt",
            "//server/share/evil.txt",
        ]
        for idx, bad_name in enumerate(bad_names):
            with self.subTest(bad_name=bad_name):
                zpath = self._make_zip(f"bad_{idx}.zip", [(bad_name, b"pwned")])
                dest = self.root / f"dest_zip_{idx}"
                with self.assertRaises(ArchiveSecurityError):
                    extract_zip_safely(zpath, dest)
                self.assertEqual(list(dest.rglob("*")), [])

    def test_tar_rejects_traversal_absolute_windows_and_unc_paths(self) -> None:
        bad_names = [
            "../evil.txt",
            "a/b/../../../evil.txt",
            "/etc/passwd",
            "C:\\evil.txt",
            "D:/evil.txt",
            "\\\\server\\share\\evil.txt",
        ]
        for idx, bad_name in enumerate(bad_names):
            with self.subTest(bad_name=bad_name):
                info = tarfile.TarInfo(bad_name)
                tpath = self._make_tar(f"bad_{idx}.tar.gz", [(info, b"pwned")])
                dest = self.root / f"dest_tar_{idx}"
                with self.assertRaises(ArchiveSecurityError):
                    extract_tar_safely(tpath, dest)
                self.assertEqual(list(dest.rglob("*")), [])

    def test_zip_rejects_unix_symlink_entries(self) -> None:
        symlink_info = zipfile.ZipInfo("link_to_secret")
        symlink_info.create_system = 3
        symlink_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zpath = self._make_zip("symlink.zip", [(symlink_info, b"/etc/passwd")])
        with self.assertRaises(ArchiveSecurityError):
            extract_zip_safely(zpath, self.dest)

    def test_tar_rejects_symlinks_hardlinks_and_devices(self) -> None:
        sym = tarfile.TarInfo("evil_sym")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        t_sym = self._make_tar("sym.tar.gz", [(sym, None)])
        with self.assertRaises(ArchiveSecurityError):
            extract_tar_safely(t_sym, self.root / "out_sym")

        lnk = tarfile.TarInfo("evil_hardlink")
        lnk.type = tarfile.LNKTYPE
        lnk.linkname = "/etc/passwd"
        t_lnk = self._make_tar("lnk.tar.gz", [(lnk, None)])
        with self.assertRaises(ArchiveSecurityError):
            extract_tar_safely(t_lnk, self.root / "out_lnk")

        fifo = tarfile.TarInfo("evil_fifo")
        fifo.type = tarfile.FIFOTYPE
        t_fifo = self._make_tar("fifo.tar.gz", [(fifo, None)])
        with self.assertRaises(ArchiveSecurityError):
            extract_tar_safely(t_fifo, self.root / "out_fifo")

    def test_zip_and_tar_bomb_size_limits(self) -> None:
        # Highly compressible zero buffer exceeds small uncompressed byte limit.
        payload = b"\x00" * 4096
        zpath = self._make_zip("bomb_size.zip", [("big.bin", payload)])
        with self.assertRaises(ArchiveSecurityError):
            extract_zip_safely(zpath, self.root / "out_zsize", max_uncompressed_bytes=1024)

        info = tarfile.TarInfo("big.bin")
        tpath = self._make_tar("bomb_size.tar.gz", [(info, payload)])
        with self.assertRaises(ArchiveSecurityError):
            extract_tar_safely(tpath, self.root / "out_tsize", max_uncompressed_bytes=1024)

    def test_zip_and_tar_bomb_file_count_limits(self) -> None:
        zpath = self._make_zip(
            "bomb_count.zip",
            [(f"f_{i}.txt", b"x") for i in range(6)],
        )
        with self.assertRaises(ArchiveSecurityError):
            extract_zip_safely(zpath, self.root / "out_zcount", max_files=5)

        tpath = self._make_tar(
            "bomb_count.tar.gz",
            [(tarfile.TarInfo(f"f_{i}.txt"), b"x") for i in range(6)],
        )
        with self.assertRaises(ArchiveSecurityError):
            extract_tar_safely(tpath, self.root / "out_tcount", max_files=5)


class TestSecretsAndLogRedaction(unittest.TestCase):
    def test_memory_secret_store_lifecycle(self) -> None:
        store = MemorySecretStore({"initial": "init-val"})
        self.assertEqual(store.get_secret("initial"), "init-val")
        self.assertIsNone(store.get_secret("missing"))

        store.set_secret("openai_api_key", "sk-live-secret-99999")
        self.assertEqual(store.get_secret("openai_api_key"), "sk-live-secret-99999")

        store.delete_secret("openai_api_key")
        self.assertIsNone(store.get_secret("openai_api_key"))

    def test_env_secret_store_lifecycle(self) -> None:
        env_key = "WOW_VR_TEST_SECRET_LLM_API_KEY"
        previous = os.environ.get(env_key)

        def _restore() -> None:
            if previous is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = previous

        self.addCleanup(_restore)

        store = EnvSecretStore(prefix="WOW_VR_TEST_SECRET_")
        store.set_secret("llm-api-key", "super-secret-value")
        self.assertEqual(os.environ.get(env_key), "super-secret-value")
        self.assertEqual(store.get_secret("llm-api-key"), "super-secret-value")

        store.delete_secret("llm-api-key")
        self.assertIsNone(store.get_secret("llm-api-key"))
        self.assertNotIn(env_key, os.environ)

    def test_log_redactor_strips_tokens_custom_secrets_and_private_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            private_root = Path(tmpdir) / "secret-workspace"
            private_root.mkdir()
            resolved_private = str(private_root.resolve())

            redactor = LogRedactor(
                secrets=("custom-vendor-key-424242",),
                private_paths=(private_root,),
            )
            redactor.register_secret("another-runtime-secret-xyz")

            sample = (
                f"Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig "
                f"key=sk-proj1234567890abcdef "
                f"custom=custom-vendor-key-424242 "
                f"extra=another-runtime-secret-xyz "
                f"api_key=rawkey987654 "
                f"path={resolved_private}/project.sqlite3"
            )
            redacted = redactor.redact_text(sample)

            self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", redacted)
            self.assertNotIn("sk-proj1234567890abcdef", redacted)
            self.assertNotIn("custom-vendor-key-424242", redacted)
            self.assertNotIn("another-runtime-secret-xyz", redacted)
            self.assertNotIn("rawkey987654", redacted)
            self.assertNotIn(resolved_private, redacted)
            self.assertIn("[REDACTED_TOKEN]", redacted)
            self.assertIn("[REDACTED_SECRET]", redacted)
            self.assertIn("[REDACTED_PATH]", redacted)

            # Verify logging.Filter integration for both msg and args.
            logger = logging.getLogger("wow_voice_remaker.test.redaction")
            logger.setLevel(logging.INFO)
            logger.propagate = False
            handler = _ListLogHandler()
            handler.addFilter(redactor)
            logger.addHandler(handler)
            self.addCleanup(lambda: logger.removeHandler(handler))

            logger.info(
                "Request failed for %s with header %s and key %s",
                f"{resolved_private}/data",
                "Bearer tok_abcdef12345678",
                "sk-secretkey99887766",
            )
            self.assertEqual(len(handler.messages), 1)
            logged = handler.messages[0]
            self.assertNotIn(resolved_private, logged)
            self.assertNotIn("tok_abcdef12345678", logged)
            self.assertNotIn("sk-secretkey99887766", logged)


if __name__ == "__main__":
    unittest.main()
