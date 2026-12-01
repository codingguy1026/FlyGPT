import unittest
from papiti_lm.corpus import CharTokenizer
from papiti_lm.grammar_curriculum import curriculum, eligible_pairs, particle
from scripts.train_papiti_foundation import key


class GrammarCurriculumTests(unittest.TestCase):
    def test_particles(self):
        self.assertEqual(particle("책", "을", "를"), "을")
        self.assertEqual(particle("사과", "을", "를"), "를")
        self.assertEqual(particle("학생", "이", "가"), "이")
        self.assertEqual(particle("친구", "이", "가"), "가")

    def test_splits_and_labels(self):
        train, dev = list(curriculum("train")), list(curriculum("dev"))
        keys = lambda rows: {key(s) for p in rows for s in (p.good,p.bad)}
        self.assertFalse(keys(train) & keys(dev))
        for rows in (train,dev):
            self.assertEqual({p.lang for p in rows}, {"ko","en"})
            self.assertEqual(len({(p.lang,p.family) for p in rows}),8)
            self.assertEqual(len(keys(rows)),2*len(rows))
            self.assertTrue(all(p.good != p.bad for p in rows))

    def test_exclusion_and_unknown(self):
        pairs = list(curriculum("train"))
        chars = sorted({c for p in pairs for s in (p.good,p.bad) for c in s})
        tok = CharTokenizer(chars)
        first = pairs[0]
        eligible = eligible_pairs(tok,"train",{key(first.bad)})
        self.assertNotIn(first,eligible)
        self.assertEqual(len(eligible),len(pairs)-1)
        self.assertEqual(eligible_pairs(CharTokenizer(["x"]),"train"),[])


if __name__ == "__main__":
    unittest.main()
