"""Synthetic checks for the paired dialogue analysis. No data assets are read."""

import json
import math
import random
import unittest

from scripts.analysis.models.multidag_cl.role_history import summarize


ARMS = ("speaker", "balanced", "parity")
SEEDS = (42, 100)


def fixture():
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            for endpoint, epoch in (("Best", 1), ("E30", 2)):
                for i, (did, pos, gold) in enumerate((("a", 0, 0), ("a", 1, 1), ("b", 0, 1))):
                    correct = {"speaker": (True, True, False) if seed == 42 else (False, True, True),
                               "balanced": (False, False, True),
                               "parity": (True, False, True)}[arm][i]
                    predicted = gold if correct else 1 - gold
                    rows.append({
                        "seed": seed, "arm": arm, "endpoint": endpoint, "epoch": epoch,
                        "utterance_id": str(i), "dialogue_id": did, "position": pos, "speaker": pos,
                        "true_label": gold, "predicted_label": predicted,
                        "logits": [math.log(5) if j == predicted else 0 for j in range(6)],
                        "probabilities": [0.5 if j == predicted else 0.1 for j in range(6)],
                    })
    return rows


class TestAnalysis(unittest.TestCase):
    def test_metrics_and_common_bootstrap(self):
        rows = fixture()
        result = summarize(rows, ARMS, SEEDS, formal=False)
        random.Random(1).shuffle(rows)
        self.assertEqual(result, summarize(rows, ARMS, SEEDS, formal=False))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        for endpoint in ("Best", "E30"):
            scores = result["endpoints"][endpoint]
            row = scores["arms"]["speaker"]["by_seed"]["42"]
            self.assertEqual(row["correct"], 2)
            self.assertEqual(row["confusion_matrix"][:2], [[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]])
            self.assertAlmostEqual(row["accuracy"], 2 / 3)
            self.assertAlmostEqual(row["weighted_f1"], 2 / 3)
            self.assertAlmostEqual(row["macro_f1"], 2 / 9)
            self.assertAlmostEqual(row["uar"], 1 / 4)
            self.assertAlmostEqual(row["nll"], (2 * math.log(2) + math.log(10)) / 3)
            pair = scores["speaker_minus_control"]["balanced"]
            self.assertEqual(pair["by_seed"]["42"]["rescue"], 2)
            self.assertEqual(pair["by_seed"]["42"]["damage"], 1)
            self.assertEqual(pair["by_seed"]["100"]["damage"], 0)
            self.assertAlmostEqual(pair["across_seeds"]["accuracy"]["mean"], 1 / 3)
            self.assertAlmostEqual(pair["across_seeds"]["rescue"]["sample_sd"], math.sqrt(0.5))
            # Both draws are either dialogue a (+3/4) or b (-1/2) at the two extremes.
            self.assertEqual(pair["accuracy_interval_95"], [-0.5, 0.75])
            self.assertEqual(scores["speaker_minus_control"]["parity"]["accuracy_interval_95"], [-0.5, 0.25])

    def test_single_seed_and_extreme_logits(self):
        rows = [r for r in fixture() if r["seed"] == 42 and r["arm"] != "parity"]
        rows[2].update(logits=[1000, 0, 0, 0, 0, 0], probabilities=[1, 0, 0, 0, 0, 0])
        scores = summarize(rows, ARMS[:2], [42], formal=False)["endpoints"]["Best"]["arms"]["speaker"]
        self.assertAlmostEqual(scores["by_seed"]["42"]["nll"], (1000 + 2 * math.log(2)) / 3)
        self.assertIsNone(scores["across_seeds"]["accuracy"]["sample_sd"])

    def test_single_seed_original_minus_transition(self):
        rows = [r for r in fixture() if r["seed"] == 42 and r["arm"] == "speaker"]
        for row in list(rows):
            gold = row["true_label"]
            rows.append(dict(row, arm="transition", predicted_label=gold,
                             logits=[math.log(5) if j == gold else 0 for j in range(6)],
                             probabilities=[0.5 if j == gold else 0.1 for j in range(6)]))
        result = summarize(rows, ("speaker", "transition"), [42], formal=False)
        for endpoint in ("Best", "E30"):
            pair = result["endpoints"][endpoint]["speaker_minus_control"]["transition"]
            self.assertEqual(pair["difference_direction"], "speaker minus transition")
            self.assertAlmostEqual(pair["by_seed"]["42"]["accuracy"], -1 / 3)
            self.assertGreater(pair["by_seed"]["42"]["nll"], 0)
            self.assertEqual(pair["by_seed"]["42"]["damage"], 1)
            self.assertEqual(pair["by_seed"]["42"]["rescue"], 0)
            self.assertIsNone(pair["across_seeds"]["accuracy"]["sample_sd"])
            self.assertEqual(pair["accuracy_interval_95"], [-1, 0])

    def test_same_checkpoint_must_match(self):
        rows = fixture()
        for row in rows:
            row["epoch"] = 2
        summarize(rows, ARMS, SEEDS, formal=False)
        # A global logit shift leaves the probabilities and loss unchanged.
        rows[0]["logits"] = [x + 1 for x in rows[0]["logits"]]
        with self.assertRaisesRegex(ValueError, "same checkpoint"):
            summarize(rows, ARMS, SEEDS, formal=False)

    def test_previous_label_by_real_speaker(self):
        rows = fixture()
        # A third turn by speaker 0 changes from 0 to 1 despite speaker 1's
        # intervening label 1. A fourth turn has the same label as the third.
        for row in list(rows):
            if row["utterance_id"] == "2":
                rows.extend(dict(row, dialogue_id="a", position=i, utterance_id=str(i + 1)) for i in (2, 3))
        result = summarize(rows, ARMS, SEEDS, formal=False)
        counts = result["endpoints"]["Best"]["arms"]["speaker"]["offline_speaker_history"]
        repeats = "errors_predicting_previous_true_label"
        self.assertEqual(counts["first"]["by_seed"]["42"]["utterances"], 3)
        self.assertIsNone(counts["first"]["by_seed"]["42"][repeats])
        self.assertIsNone(counts["first"]["across_seeds"][repeats])
        self.assertEqual(counts["unchanged"]["by_seed"]["42"][repeats], 0)
        self.assertEqual(counts["changed"]["by_seed"]["42"][repeats], 1)
        self.assertEqual(counts["changed"]["by_seed"]["100"]["correct"], 1)
        self.assertEqual(counts["changed"]["across_seeds"][repeats]["mean"], 0.5)

    def test_reject_tampering(self):
        for name, value in (
                ("seed", 9), ("arm", "spoof"), ("endpoint", "E3"), ("epoch", 0),
                ("true_label", 2), ("true_label", False), ("predicted_label", 1), ("speaker", 1),
                ("dialogue_id", "b"), ("position", 1), ("utterance_id", "missing"),
                ("logits", [math.nan] * 6), ("logits", [0] * 5),
                ("probabilities", [1, 0, 0, 0, 0, 0])):
            with self.subTest(field=name, value=value):
                rows = fixture()
                rows[0][name] = value
                with self.assertRaises(ValueError):
                    summarize(rows, ARMS, SEEDS, formal=False)
        rows = fixture()
        for bad_rows in (rows[:-1], rows[3:], rows + rows[:1], []):
            with self.assertRaises(ValueError):
                summarize(bad_rows, ARMS, SEEDS, formal=False)
        for r in rows:
            if r["endpoint"] == "E30":
                r["epoch"] = 30
        with self.assertRaisesRegex(ValueError, "formal development population"):
            summarize(rows, ARMS, SEEDS)
        for r in rows:
            if r["position"] == 1:
                r["position"] = 2
        with self.assertRaisesRegex(ValueError, "dialogue position"):
            summarize(rows, ARMS, SEEDS, formal=False)


if __name__ == "__main__":
    unittest.main()
