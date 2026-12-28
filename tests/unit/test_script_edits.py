"""Review edits are tied to the exact source and spoken script that was shown."""

from __future__ import annotations

import json
import unittest

from tests.helpers import temp_dir
from wow_voice_remaker.domain import DeliveryPlan, RemakerError
from wow_voice_remaker.gui.views.script_review_view import ScriptReviewPresenter
from wow_voice_remaker.services import StudioService


class TestScriptEdits(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(temp_dir("wvr_script_"))
        self.svc = self.enterContext(StudioService.init_project(tmp / "project"))
        self.csv = tmp / "lines.csv"
        self._import("Look for the $P marker.")
        self.svc.prepare_text(auto_approve_deterministic=True)
        self.row, = self.svc.list_utterances()
        self.uid = self.row["id"]

    def _import(self, line: str) -> str:
        self.csv.write_text(
            f"source,quest,text,id,name\naccept,1,{line},25,Keeper\n", encoding="utf-8"
        )
        return self.svc.apply_corpus("voiceover_csv", self.csv).source_id

    def test_markup_only_line_requires_a_script_before_approval_or_rendering(self) -> None:
        self.csv.write_text(
            "source,quest,text,id,name\naccept,2,|Ticon:24|t$B|n,25,Keeper\n", encoding="utf-8"
        )
        self.svc.apply_corpus("voiceover_csv", self.csv)
        uid, = [r["id"] for r in self.svc.list_utterances() if r["id"] != self.uid]
        result = self.svc.prepare_text(utterance_ids=[uid], auto_approve_deterministic=True)
        self.assertEqual((result["approved_count"], result["needs_review_count"]), (0, 1))
        revision_id, = result["revision_ids"]
        self.assertEqual(self.svc.approve_revisions("editor", include_needs_review=True,
                                                   revision_ids=[revision_id]), 0)
        with self.assertRaisesRegex(ValueError, "empty"):
            self.svc.approve_revision(revision_id, "editor")
        self.svc.seed_archetypes(auto_approve=True, reviewed_by="tester")
        self.assertEqual(self.svc.build_render_queue().skipped_excluded, 1)
        self.assertFalse(any(j["utterance_revision_id"] == revision_id
                             for j in self.svc.list_render_jobs()))
        self.svc.update_revision_text(uid, "Look here.", "tester")
        self.assertEqual(self.svc.build_render_queue(only_approved_revisions=True).created, 1)

    def test_non_english_project_does_not_auto_approve_an_english_player_label(self) -> None:
        self.csv.write_text(
            "source,quest,text,id,name\naccept,1,Hallo $N. Bring 2g.,20,Hüter\n"
            "accept,2,Bring 5g und 50%.,20,Hüter\n", encoding="utf-8",
        )
        with StudioService.init_project(self.csv.parent / "german", locale="deDE") as svc:
            svc.apply_corpus("voiceover_csv", self.csv)
            result = svc.prepare_text(auto_approve_deterministic=True)
            self.assertEqual((result["approved_count"], result["needs_review_count"]), (1, 1))
            self.assertEqual(svc.coverage_report().unsupported_dynamic_variables, {"$N": 1})
            saved = svc.db.fetchall("SELECT spoken_text, approval_status FROM utterance_revision")
            self.assertEqual(dict(saved), {
                "Hallo $N. Bring 2g.": "needs_review", "Bring 5g und 50%.": "approved",
            })

    def test_correcting_a_placeholder_preserves_style_but_clears_the_flag(self) -> None:
        plan = DeliveryPlan(style="urgent", pace=1.2, energy=0.8, tags=("warning",))
        self.svc.update_revision_text(
            self.uid, "Find the $P marker.", "editor", approve=False, delivery_plan=plan,
        )
        changed = self.svc.update_revision_text(
            self.uid, "Find the site marker.", "editor", approve=False,
        )
        self.assertEqual(changed["dynamic_var_status"], "resolved_neutral")
        self.assertEqual(changed["approval_status"], "draft")
        self.assertEqual(json.loads(changed["delivery_plan_json"]), plan.to_dict())
        self.assertEqual(self.svc.list_utterances()[0]["source_text"], self.row["source_text"])
        flagged = self.svc.update_revision_text(
            self.uid, "Find the $Z marker.", "editor", approve=False,
        )
        self.assertEqual(flagged["approval_status"], "needs_review")
        self.assertEqual(flagged["dynamic_var_status"], "unsupported_dynamic")
        self.assertEqual(self.svc.approve_revisions("editor"), 0)

    def test_omission_policy_remains_in_effect_until_reprepared(self) -> None:
        self.svc.prepare_text(policy="omit_dynamic")
        changed = self.svc.update_revision_text(self.uid, "Find the site marker.", "tester")
        self.assertEqual(changed["dynamic_var_status"], "excluded_dynamic")
        self.assertEqual(self.svc.coverage_report().dynamic_exclusions, 1)

    def test_old_editor_cannot_replace_or_approve_a_newer_script(self) -> None:
        presenter = ScriptReviewPresenter(self.svc)
        presenter.refresh()
        latest = self.svc.update_revision_text(self.uid, "Newer.", "reviewer", approve=False)
        with self.assertRaises(RemakerError):
            presenter.update_revision_text(self.uid, "Stale.", "editor")
        with self.assertRaises((RemakerError, KeyError)):
            presenter.approve_revision(self.row["latest_revision_id"], "editor")
        self.assertEqual(self.svc.list_utterances()[0]["latest_revision_id"], latest["id"])
        self.assertEqual(self.svc.approve_revisions("reviewer"), 1)

    def test_stale_edit_cannot_relabel_script_after_conflict_resolution(self) -> None:
        replacement = self._import("The gate is on the other side.")
        presenter = ScriptReviewPresenter(self.svc)
        presenter.refresh()
        conflict, = self.svc.list_conflicts(status="open")
        self.svc.resolve_conflict(conflict.id, replacement, "reviewer")
        with self.assertRaises(RemakerError):
            presenter.update_revision_text(self.uid, "Find the site marker.", "editor")
        self.assertIsNone(self.svc.list_utterances()[0]["latest_revision_id"])
