"""Use only synthetic placeholders to check log hygiene and worker isolation."""

from __future__ import annotations

import logging
import os
import sys
import types
import unittest
from unittest.mock import patch

from wow_voice_remaker.security.secrets import (
    KeyringSecretStore,
    LogRedactor,
    get_default_secret_store,
)
from wow_voice_remaker.workers.supervisor import WorkerSupervisor


class TestPrivateSettings(unittest.TestCase):
    def test_missing_keyring_uses_session_storage_for_new_values(self) -> None:
        key = "WOW_VR_SECRET_DEMO_KEY"
        with (
            patch.object(KeyringSecretStore, "is_available", return_value=False),
            patch.dict(os.environ, {key: "from-test-environment"}),
        ):
            store = get_default_secret_store()
            self.assertEqual(store.get_secret("demo_key"), "from-test-environment")
            store.set_secret("demo_key", "only-in-test-session")
            self.assertEqual(store.get_secret("demo_key"), "only-in-test-session")
            self.assertEqual(os.environ[key], "from-test-environment")
            store.delete_secret("demo_key")
            self.assertIsNone(store.get_secret("demo_key"))
            self.assertEqual(os.environ[key], "from-test-environment")

    def test_unavailable_keyring_backend_is_not_reported_as_usable(self) -> None:
        keyring = types.SimpleNamespace(get_keyring=lambda: types.SimpleNamespace(priority=0))
        with patch.dict(sys.modules, {"keyring": keyring}):
            self.assertFalse(KeyringSecretStore.is_available())

    def test_worker_does_not_inherit_studio_secrets(self) -> None:
        private = "WOW_VR_SECRET_DEMO_KEY"
        with patch.dict(os.environ, {private: "synthetic-placeholder", "DEMO_OK": "yes"}):
            supervisor = WorkerSupervisor(["unused"])
            child = supervisor._build_env()
            self.assertNotIn(private, child)
            self.assertEqual(child["DEMO_OK"], "yes")
            self.assertEqual(child["HF_HUB_OFFLINE"], "1")
            self.assertEqual(child["TRANSFORMERS_OFFLINE"], "1")

    def test_redact_after_formatting_and_on_exception(self) -> None:
        redactor = LogRedactor(secrets=("synthetic-placeholder",))
        logger = logging.Logger("mock-private-output")
        logger.addFilter(redactor)
        messages: list[str] = []
        handler = logging.Handler()
        handler.emit = lambda record: messages.append(handler.format(record))
        logger.addHandler(handler)
        try:
            raise ValueError("synthetic-placeholder")
        except ValueError:
            logger.exception(
                "Details %s and %s", {"nested": ["synthetic-placeholder"]},
                {"api_key": "test-key-not-registered"},
            )
        self.assertIn("ValueError", messages[0])
        self.assertNotIn("synthetic-placeholder", messages[0])
        self.assertNotIn("test-key-not-registered", messages[0])
        self.assertIn("[REDACTED_SECRET]", messages[0])
