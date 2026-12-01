import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts import train_papiti_v079 as experiment


class Tokenizer:
    def encode(self, text):
        return [9, 10]

    def prompt(self, text):
        return [1, 2, 3]


class Model:
    config = SimpleNamespace(context=5)
    training = True

    def train(self, mode):
        self.training = mode


class DualMiningTests(unittest.TestCase):
    def test_dual_modes_same_prefixes_and_current_model(self):
        model = Model()
        candidates = [("one", "A little ", [9, 10, 11]),
                      ("two", "A big ", [9, 10, 12])]
        calls = []

        def trace(current, tok, prompt, prefix, temp, seed):
            self.assertIs(current, model)
            self.assertEqual(prompt, experiment.PROMPTS["en"])
            calls.append((temp, prefix, seed))
            current.train(False)
            return {"generated_token_ids": [7 if temp == 0 else 8] * 8}

        with patch.object(experiment, "trace", side_effect=trace):
            banks = experiment.mine(model, Tokenizer(), candidates, set(), 2, 42)
        self.assertEqual([c[1] for c in calls[:2]], [c[1] for c in calls[2:]])
        self.assertEqual([c[0] for c in calls], [0., 0., .8, .8])
        self.assertNotEqual(calls[2][2], calls[3][2])
        self.assertTrue(banks["greedy"] and banks["sampling"])
        self.assertEqual({r["bad"] for r in banks["greedy"]}, {7})
        self.assertEqual({r["bad"] for r in banks["sampling"]}, {8})
        self.assertTrue(model.training)

    def test_gold_and_natural_loops_excluded_for_both_modes(self):
        model = Model()
        candidates = [("one", "A little ", [9, 10] + [7] * 8)]
        with patch.object(experiment, "trace",
                          return_value={"generated_token_ids": [7] * 6}):
            self.assertEqual(experiment.mine(model, Tokenizer(), candidates, set(), 1, 42),
                             {"greedy": [], "sampling": []})
            candidates = [("one", "A little ", [9, 10, 11])]
            self.assertEqual(experiment.mine(model, Tokenizer(), candidates, {(7,)}, 1, 42),
                             {"greedy": [], "sampling": []})

    def test_balanced_batch_and_empty_mode(self):
        banks = {"greedy": list(range(10)), "sampling": list(range(20, 30))}
        batch, counts = experiment.balanced_batch(banks, random.Random(42), 8)
        self.assertEqual(counts, {"greedy": 4, "sampling": 4})
        self.assertEqual(len(set(batch)), 8)
        banks["sampling"] = []
        batch, counts = experiment.balanced_batch(banks, random.Random(42), 8)
        self.assertEqual(counts, {"greedy": 8, "sampling": 0})
        self.assertEqual(len(set(batch)), 8)
        banks["greedy"] = []
        self.assertEqual(experiment.balanced_batch(banks, random.Random(42), 8),
                         ([], {"greedy": 0, "sampling": 0}))

    def test_balanced_batch_scarce_mode(self):
        banks = {"greedy": list(range(10)), "sampling": [20]}
        batch, counts = experiment.balanced_batch(banks, random.Random(42), 8)
        self.assertEqual(counts, {"greedy": 7, "sampling": 1})
        self.assertEqual(len(set(batch)), 8)


if __name__ == "__main__":
    unittest.main()
