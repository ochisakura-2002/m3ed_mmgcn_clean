"""Recovery boundary and source/receipt tests. All paths are temporary CPU fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts.workflows.benchmarks.run_merc_role_history import (
    ROOT, paths_for, paths_and_journal, check_registration, workflow,
)
from scripts.runtime.multidag_cl_r3_screen.evidence import durable_json
from scripts.runtime.multidag_cl_role_history.evidence import changes


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        root = ROOT / "tmp"
        root.mkdir(exist_ok=True)
        fixture = TemporaryDirectory(dir=root, prefix="role_history_")
        self.addCleanup(fixture.cleanup)
        self.args = SimpleNamespace(action="preflight", candidate_head=None,
                                    synthetic_dir=Path(fixture.name), stop_after=None)
        self.paths = paths_for(self.args)
        self.paths.manifest_root.mkdir(parents=True)
        self.receipt = {"epochs": 2, "steps_per_epoch": 2, "binding_sha256": "c" * 64}
        self.state = {"started": [], "completed": []}

    def job(self, mode="speaker"):
        return (mode, *paths_and_journal(self.paths, mode, self.receipt))

    def test_empty_interrupted_owner(self):
        self.job()[2].initialize()
        check_registration([self.job()], self.state)
        self.job()[1].mkdir(parents=True)
        with self.assertRaises(ValueError):
            check_registration([self.job()], self.state)

    def test_no_adoption_out_of_order(self):
        self.job("transition")[2].initialize()
        with self.assertRaises(ValueError):
            check_registration([self.job(), self.job("transition")], self.state)

    def test_unsettled_intent_stops(self):
        journal = self.job()[2]
        journal.initialize()
        durable_json(journal.path, {**journal.record, "intent": 1, "phase": "INTENT"})
        with self.assertRaises(ValueError):
            self.job()

    def test_missing_preflight_cannot_collect_or_train(self):
        for action in ("run", "resume", "collect"):
            self.args.action = action
            with self.assertRaises(FileNotFoundError):
                workflow(self.args)
        self.assertFalse(self.paths.runs_root.exists())

    def test_disallow_unsafe_location(self):
        self.args.synthetic_dir = ROOT / "outputs" / "role_history_bad"
        with self.assertRaises(ValueError):
            paths_for(self.args)

    def test_change_population(self):
        self.assertEqual(changes([("a", 1, 2), ("b", 0, 3), ("c", 1, 3), ("d", 0, 3)]), 1)
