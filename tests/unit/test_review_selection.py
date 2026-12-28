"""Approval from the paged desktop view must apply to the revisions shown."""

from __future__ import annotations

import unittest

from tests.helpers import temp_dir
from wow_voice_remaker.domain import ConfigError
from wow_voice_remaker.server import StudioAPIServer
from wow_voice_remaker.services import StudioService


class ReviewSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("studio-review-"))
        self.svc = self.enterContext(StudioService.init_project(tmp / "project"))
        csv = tmp / "lines.csv"
        csv.write_text(
            "source,quest,text,display_id,race,sex,name,type,id\n"
            "accept,123,The crown is in the castle.,90,human,male,Greg,creature,12\n"
            "complete,123,Thank you for your service.,90,human,male,Greg,creature,12\n",
            encoding="utf-8",
        )
        self.svc.apply_corpus("voiceover_csv", csv)
        self.svc.prepare_text()
        self.rows = self.svc.list_utterances()
        self.api = StudioAPIServer(project_root=tmp / "project")
        self.addCleanup(self.api.shutdown)

    def _approve(self, **selection: object) -> int:
        _, result = self.api._dispatch("POST", "/api/utterances/approve", selection)
        return result["approved_count"]

    def test_selected_revision_only(self) -> None:
        self.assertEqual(self._approve(revision_ids=[self.rows[1]["latest_revision_id"]]), 1)
        self.assertEqual(
            [r["revision_approval_status"] for r in self.svc.list_utterances()],
            ["draft", "approved"],
        )

    def test_stale_review_cannot_authorize_new_draft(self) -> None:
        old = self.rows[0]
        self.svc.prepare_text(utterance_ids=[old["id"]])
        self.assertEqual(self._approve(revision_ids=[old["latest_revision_id"]]), 0)
        self.assertEqual(
            [r["revision_approval_status"] for r in self.svc.list_utterances()], ["draft", "draft"]
        )

    def test_empty_or_invalid_selection_never_approves_the_workspace(self) -> None:
        for field in ("revision_ids", "utterance_ids"):
            self.assertEqual(self._approve(**{field: []}), 0)
            for value in (None, "id", {}, [" "], [1]):
                with self.subTest(field=field, value=value), self.assertRaises(ConfigError):
                    self._approve(**{field: value})
        self.assertEqual(self._approve(), 2)
