"""Offline checks for causal corruption and decoding diagnostics."""
import random
import unittest

from papiti_lm.corpus import BOS, USER, ASSISTANT, EOS, PAD
from scripts.train_papiti_robust import corrupt_context
from scripts.eval_papiti_robust import repeated_trigram_count


class RobustTests(unittest.TestCase):
    def test_only_earlier_response_tokens_are_possible(self):
        x = [BOS, USER, 10, ASSISTANT, 11, 12, 13, 14]
        y = [-100, -100, -100, 11, 12, 13, 14, EOS]
        source = x[:]
        targets = y[:]
        out, count = corrupt_context(x, y, random.Random(42), 1.)
        self.assertEqual(out[:5], x[:5])
        for i in range(5, len(x)):
            self.assertIn(out[i], x[4:i])
        self.assertEqual(count, 3)
        self.assertEqual(x, source)
        self.assertEqual(y, targets)

    def test_zero_rate_identity_and_no_special_changes(self):
        x = [BOS, USER, 10, ASSISTANT, 11, 12, PAD]
        y = [-100, -100, -100, 11, 12, EOS, -100]
        out, count = corrupt_context(x, y, random.Random(42), 0.)
        self.assertEqual(out, x)
        self.assertEqual(count, 0)
        out, _ = corrupt_context(x, y, random.Random(42), 1.)
        self.assertEqual(out[-1], PAD)

    def test_reproducibility(self):
        x = [BOS, USER, 10, ASSISTANT, 11, 12, 13, 14, 15]
        y = [-100, -100, -100, 11, 12, 13, 14, 15, EOS]
        self.assertEqual(corrupt_context(x, y, random.Random(4), .8),
                         corrupt_context(x, y, random.Random(4), .8))

    def test_repeated_trigrams(self):
        self.assertEqual(repeated_trigram_count([1, 2, 3, 1, 2, 3]), 1)
        self.assertEqual(repeated_trigram_count([1, 2]), 0)
        self.assertEqual(repeated_trigram_count([1, 1, 1, 1]), 1)


if __name__ == "__main__":
    unittest.main()
