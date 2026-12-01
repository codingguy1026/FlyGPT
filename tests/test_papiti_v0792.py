import unittest
from scripts import train_papiti_v0792 as exp


class Tokenizer:
    def encode(self, text):
        return [8] * len(text.split())
    def prompt(self, text):
        return [1, 2, 3]


class CurriculumTests(unittest.TestCase):
    def test_article_hits_and_diagnostic_exclusion(self):
        self.assertEqual(exp.article_hits("I saw an eagle."), [("an","eagle")])
        self.assertFalse(exp.clean_supplement("I saw an eagle.", {"eagle"}, set(),
                                              Tokenizer(), 256, "an"))
        self.assertFalse(exp.clean_supplement("I saw an eagle and a bird.", set(), set(),
                                              Tokenizer(), 256, "an"))
        self.assertTrue(exp.clean_supplement("I saw an eagle.", set(), set(),
                                             Tokenizer(), 256, "an"))

    def test_matched_budgets(self):
        for q in exp.QUOTAS.values():
            self.assertEqual(sum(q["natural"].values()), 64)
            self.assertEqual(sum(q["synthetic"].values()), 192)
        balanced = exp.QUOTAS["articles"]
        self.assertEqual(sum(x["an"] for x in balanced.values()), 128)
        self.assertEqual(sum(x["a"] for x in balanced.values()), 128)

    def test_original_frames_single_indefinite_article(self):
        for art,nouns in exp.NOUNS.items():
            for frame in exp.FRAMES:
                for noun in nouns:
                    self.assertEqual(len(exp.article_hits(frame.format(art+" "+noun))), 1)

    def test_broad_nonadjacent_span(self):
        block = [10,11,12,13,14,15]
        ids = block+[20,21]+block
        self.assertTrue(any(pos == len(ids)-1 and list(b) == block
                            for pos,b in exp.broad_hits(ids)))
        self.assertEqual(list(exp.loop_hits(ids)), [])

    def test_broad_does_not_flag_one_occurrence(self):
        self.assertEqual(exp.broad_hits(list(range(10,24))), [])


if __name__ == "__main__":
    unittest.main()
