import unittest
from scripts.audit_papiti_v0791 import describe_record, summarize, trigram_hits


class DetectorTests(unittest.TestCase):
    def record(self, ids, eos=True):
        return describe_record({"generated_token_ids": ids,
                                "new_token_count": len(ids), "eos": eos})

    def test_nonadjacent_trigram_detected_without_strict_loop(self):
        r = self.record([7, 8, 9, 10, 11, 7, 8, 9])
        self.assertEqual(r["repeat_positions"], [7])
        self.assertEqual(r["strict_loop_positions"], [])
        self.assertTrue(r["repeat_without_strict_loop"])
        self.assertIsNone(r["human_error_label"])

    def test_strict_loop_detected(self):
        r = self.record([7, 8] * 4)
        self.assertTrue(r["strict_loop_positions"])
        self.assertFalse(r["repeat_without_strict_loop"])

    def test_no_repetition_and_empty_eos(self):
        a = self.record([7, 8, 9, 10])
        b = self.record([])
        self.assertFalse(a["review_required"])
        self.assertTrue(b["review_required"])
        s = summarize([a, b])
        self.assertEqual(s["eos"], 2)
        self.assertEqual(s["empty_continuations"], 1)
        self.assertEqual(s["repeat_rate"], 0.)

    def test_trigram_counts_each_extra_occurrence(self):
        self.assertEqual(len(trigram_hits([7] * 6)), 3)


if __name__ == "__main__":
    unittest.main()
