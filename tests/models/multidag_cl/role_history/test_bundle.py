"""Regression tests for bounded, repeatable publication of development results."""

from hashlib import sha256
import math
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from scripts.runtime.multidag_cl_role_history.bundle import ARMS, COUNTERS, collect, verify


def fixture():
    hold = {"test_policy": "HOLD", **dict.fromkeys(COUNTERS, 0)}
    binding = "a" * 64
    receipt = {"synthetic": True, "seed": 2026, "epochs": 1, "steps_per_epoch": 1,
               "binding_sha256": binding, "head": "b" * 40, "arms": ARMS, "hold": hold}
    runs, ledgers, rows = {}, {}, []
    for arm in ARMS:
        prediction = {"utterance_id": "u", "dialogue_id": "d", "speaker": 0, "position": 0,
                      "true_label": 0, "predicted_label": 0, "logits": [0] * 6, "probabilities": [1/6] * 6}
        metric = {"loss": math.log(6), "valid_target_count": 1, "accuracy": 1.0, "weighted_f1": 1.0,
                  "macro_f1": 1/6, "uar": 1/6}
        matrix = [[0] * 6 for _ in range(6)]
        matrix[0][0] = 1
        report = {"metrics": metric, "predictions": [prediction], "confusion_matrix": matrix}
        step = {"step": 1, "valid_targets": 1}
        last = "f" * 64
        runs[arm] = {**hold, "experiment": {"routing": arm, "binding": binding, "seed": 2026},
                     "synthetic_only": True, "Best": report, "E30": report, "optimizer_steps": 1,
                     "initialization": {}, "batch_pairing": {}, "checkpoints": {"last_model.pt": last},
                     "history": [{"epoch": 1, "dev": metric, "fit": metric, "steps": [step]}],
                     "best_epoch": 1, "endpoint_epoch": 1}
        ledgers[arm] = {"trajectory": arm, "recipe_sha256": binding, "seed": 2026, "rows": [step],
                        "commits": [{"epoch": 1, "step": 1, "last_sha256": last}],
                        "intent": None, "phase": "EPOCH_COMMITTED"}
        rows.extend(dict(prediction, arm=arm, endpoint=e, epoch=1, seed=2026) for e in ("Best", "E30"))
    return dict(receipt=receipt, runs=runs, ledgers=ledgers, rows=rows)


class TestBundle(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[4] / "tmp"
        root.mkdir(exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)

    def test_idempotent_and_no_overwrite(self):
        payload = fixture()
        summary = collect(self.directory, **payload)
        self.assertEqual(summary["updates"], 4)
        self.assertEqual(summary["decision"], "SYNTHETIC_ONLY")
        self.assertEqual(summary, collect(self.directory, **payload))
        payload["receipt"]["note"] = "different evidence"
        with self.assertRaises(ValueError):
            collect(self.directory, **payload)
        self.assertEqual(summary, verify(Path(summary["archive"]), summary["sha256"]))

    def test_reject_corruption_and_unsafe_members(self):
        summary = collect(self.directory, **fixture())
        path = Path(summary["archive"])
        with self.assertRaises(ValueError):
            verify(path, "0" * 64)
        with ZipFile(path, "a") as archive:
            archive.writestr("../escape", b"invalid")
        with self.assertRaises(ValueError):
            verify(path, sha256(path.read_bytes()).hexdigest())

    def test_reject_tampering_before_publication(self):
        for section, key, value in (("runs", "best_epoch", 2), ("runs", "test_labels_inspected", 1),
                                    ("ledgers", "intent", 2), ("ledgers", "rows", [])):
            payload = fixture()
            payload[section]["transition"][key] = value
            with self.assertRaises(ValueError):
                collect(self.directory, **payload)
        self.assertFalse(list(self.directory.iterdir()))
